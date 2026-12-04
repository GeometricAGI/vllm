# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred-commit GDN MTP decode against the fused kernel, bit for bit.

Multi-step decodes with random acceptance run through both. The deferred side
also takes the per-position path on some steps (materialize, the fused kernel as
a stand-in for the Triton path, save_drafts), as a batch with prefills does.
Outputs must match on every step and the accepted states at the end.

With ``compact``, the deferred side keeps only slot[0] and slot[1] of each row
(the rest are the null block, as VLLM_GDN_DEFERRED_COMPACT_STATE allocates),
materializes in place into slot[0], and its per-position path reads slot[0].

Set GDN_DEFERRED_CHECKPOINT to a Qwen3.8 safetensors file to use a real layer's
A_log, dt_bias and norm weight instead of random ones.
"""

import json
import os
import struct

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("CUDA only", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.mamba.ops import gdn_deferred_commit as dc  # noqa: E402

if not hasattr(torch.ops._C, "fused_gdn_decode_post_conv_mtp"):
    pytest.skip("fused GDN decode op not built", allow_module_level=True)

D = 128
DEV = "cuda"


def _checkpoint_params(path: str, layer: int):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name in ("A_log", "dt_bias", "norm.weight"):
            key = f"model.language_model.layers.{layer}.linear_attn.{name}"
            meta = header[key]
            assert meta["dtype"] == "BF16"
            start, end = meta["data_offsets"]
            f.seek(base + start)
            raw = bytearray(f.read(end - start))
            out[name] = torch.frombuffer(raw, dtype=torch.bfloat16).clone().to(DEV)
    return out


class Case:
    def __init__(
        self, n_req, width, H, HV, state_dtype, dt_dtype, norm_dtype, gen, real=None
    ):
        self.n_req, self.width, self.H, self.HV = n_req, width, H, HV
        n_slots = 1 + n_req * width
        self.state0 = (
            torch.randn(n_slots, HV, D, D, generator=gen, device=DEV) * 0.05
        ).to(state_dtype)
        perm = torch.randperm(n_req * width, generator=gen, device=DEV) + 1
        self.idx = perm.to(torch.int32).view(n_req, width).contiguous()
        if real is not None:
            self.a_log = real["A_log"].float()
            self.dt_bias = real["dt_bias"].to(dt_dtype)
            self.norm_w = real["norm.weight"].to(norm_dtype)
        else:
            self.a_log = torch.log(torch.rand(HV, generator=gen, device=DEV) * 15 + 1)
            self.dt_bias = torch.randn(HV, generator=gen, device=DEV).to(dt_dtype)
            self.norm_w = (torch.rand(D, generator=gen, device=DEV) + 0.5).to(
                norm_dtype
            )

    def inputs(self, lens, gen):
        total = int(sum(lens))
        cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device=DEV)
        cu[1:] = torch.tensor(lens, device=DEV).cumsum(0)
        mixed = torch.randn(
            total, 2 * self.H * D + self.HV * D, generator=gen, device=DEV
        ).bfloat16()
        a = torch.randn(total, self.HV, generator=gen, device=DEV).bfloat16()
        b = torch.randn(total, self.HV, generator=gen, device=DEV).bfloat16()
        gate = torch.randn(total, self.HV, D, generator=gen, device=DEV).bfloat16()
        return cu, mixed, a, b, gate


def _fused(c, state, idx, acc, cu, mixed, a, b, gate, act):
    out = torch.empty(mixed.size(0), c.HV, D, device=DEV, dtype=torch.bfloat16)
    ops.fused_gdn_decode_post_conv_mtp(
        mixed,
        a,
        b,
        c.a_log,
        c.dt_bias,
        idx,
        cu,
        acc,
        state,
        gate,
        c.norm_w,
        out,
        D**-0.5,
        1e-6,
        act,
    )
    return out


def _deferred(c, state, idx, acc, cu, mixed, a, b, gate, act):
    out = torch.empty(mixed.size(0), c.HV, D, device=DEV, dtype=torch.bfloat16)
    dc.decode(
        mixed,
        a,
        b,
        c.a_log,
        c.dt_bias,
        idx,
        cu,
        acc,
        state,
        gate,
        c.norm_w,
        out,
        D**-0.5,
        1e-6,
        act,
    )
    return out


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def run_case(
    n_req,
    width,
    H=16,
    HV=48,
    state_dtype=torch.float32,
    dt_dtype=torch.bfloat16,
    norm_dtype=torch.bfloat16,
    act="silu",
    steps=24,
    fallback_p=0.25,
    var_len=True,
    pad=0,
    seed=0,
    compact=False,
):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    real = None
    ckpt = os.environ.get("GDN_DEFERRED_CHECKPOINT")
    if ckpt and HV == 48 and H == 16:
        real = _checkpoint_params(ckpt, layer=(seed % 16) * 4)  # 4k is linear attention
    c = Case(n_req, width, H, HV, state_dtype, dt_dtype, norm_dtype, gen, real)
    ref_state = c.state0.clone()
    def_state = c.state0.clone()
    acc = torch.ones(n_req, dtype=torch.int32, device=DEV)
    fallbacks = 0
    for step in range(steps):
        lens = (
            torch.randint(1, width + 1, (n_req,), generator=gen, device=DEV).tolist()
            if var_len
            else [width] * n_req
        )
        idx, acc_in = c.idx, acc
        if pad:
            # CUDA-graph padding: trailing rows with no tokens, null slots, accepted 1.
            lens = lens + [0] * pad
            idx = torch.cat(
                [c.idx, torch.zeros(pad, width, dtype=torch.int32, device=DEV)]
            )
            acc_in = torch.cat([acc, torch.ones(pad, dtype=torch.int32, device=DEV)])
        cu, mixed, a, b, gate = c.inputs(lens, gen)
        out_ref = _fused(c, ref_state, idx, acc_in, cu, mixed, a, b, gate, act)
        def_idx = idx
        if compact:
            def_idx = idx.clone()
            def_idx[:, 2:] = 0
        if torch.rand(1, generator=gen, device=DEV).item() < fallback_p:
            fallbacks += 1
            dc.materialize(def_idx, acc_in, def_state, in_place=compact)
            # Compact: the accepted state is in slot[0], which is where the
            # per-position path reads it given accepted counts of 1.
            path_acc = torch.ones_like(acc_in) if compact else acc_in
            out_def = _fused(
                c, def_state, def_idx, path_acc, cu, mixed, a, b, gate, act
            )
            dc.save_drafts(mixed, a, b, c.a_log, c.dt_bias, def_idx, cu, def_state)
        else:
            out_def = _deferred(
                c, def_state, def_idx, acc_in, cu, mixed, a, b, gate, act
            )
        torch.accelerator.synchronize()
        if not torch.equal(_bits(out_ref), _bits(out_def)):
            diff = (out_ref.float() - out_def.float()).abs()
            raise AssertionError(
                f"step {step}: outputs differ in {int((diff > 0).sum())} values "
                f"(max {diff.max().item():.3g})"
            )
        lens_t = torch.tensor(lens[:n_req], device=DEV, dtype=torch.int32)
        acc = torch.minimum(
            torch.randint(
                1, width + 1, (n_req,), generator=gen, device=DEV, dtype=torch.int32
            ),
            lens_t,
        )
    final_idx = c.idx
    if compact:
        final_idx = c.idx.clone()
        final_idx[:, 2:] = 0
    dc.materialize(final_idx, acc, def_state, in_place=compact)
    torch.accelerator.synchronize()
    rows = torch.arange(n_req, device=DEV)
    src = c.idx[rows, (acc - 1).long()].long()
    dst = c.idx[:, 0].long() if compact else src
    assert torch.equal(_bits(ref_state[src]), _bits(def_state[dst])), (
        "final states differ"
    )
    assert torch.isfinite(def_state[dst].float()).all()
    return fallbacks


@pytest.mark.parametrize("n_req", [1, 3, 8, 48, 64])
@pytest.mark.parametrize("width", [2, 4, 5])
def test_qwen38_shapes(n_req, width):
    run_case(n_req, width, seed=n_req * 10 + width)


@pytest.mark.parametrize("dt_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("norm_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("act", ["silu", "sigmoid"])
def test_dtypes_and_gates(dt_dtype, norm_dtype, act):
    run_case(16, 4, dt_dtype=dt_dtype, norm_dtype=norm_dtype, act=act, steps=12, seed=7)


def test_bfloat16_state_rejected():
    # The fused kernel rounds a bfloat16 state after every position; a replay
    # from slot[0] cannot reproduce that, so deferred commit refuses it.
    with pytest.raises(RuntimeError, match="float32 state"):
        run_case(4, 4, state_dtype=torch.bfloat16, steps=2, fallback_p=0.0, seed=3)


@pytest.mark.parametrize("H,HV", [(16, 16), (16, 32), (8, 32), (4, 32)])
def test_head_ratios(H, HV):
    run_case(8, 4, H=H, HV=HV, steps=12, seed=11)


@pytest.mark.parametrize("n_req", [2, 40])
def test_cuda_graph_padding(n_req):
    run_case(n_req, 4, pad=5, seed=13)


def test_no_fallback_full_windows():
    run_case(48, 4, fallback_p=0.0, var_len=False, steps=40, seed=17)


def test_every_step_fallback():
    run_case(24, 4, fallback_p=1.0, steps=16, seed=19)


def test_invalid_rows_zero_like_fused():
    # accepted out of range, or a null slot[0]: both kernels write zeros.
    gen = torch.Generator(device=DEV).manual_seed(23)
    c = Case(4, 4, 16, 48, torch.float32, torch.bfloat16, torch.bfloat16, gen)
    cu, mixed, a, b, gate = c.inputs([4, 4, 4, 4], gen)
    idx = c.idx.clone()
    idx[3, 0] = 0
    acc = torch.tensor([0, 5, 1, 1], dtype=torch.int32, device=DEV)
    out_ref = _fused(c, c.state0.clone(), idx, acc, cu, mixed, a, b, gate, "silu")
    out_def = _deferred(c, c.state0.clone(), idx, acc, cu, mixed, a, b, gate, "silu")
    for r in (0, 1, 3):
        assert out_ref[4 * r : 4 * r + 4].abs().max().item() == 0.0
        assert out_def[4 * r : 4 * r + 4].abs().max().item() == 0.0
    assert torch.equal(_bits(out_ref[8:12]), _bits(out_def[8:12]))


@pytest.mark.parametrize("n_req", [1, 8, 48])
@pytest.mark.parametrize("width", [2, 4, 5])
@pytest.mark.parametrize("fallback_p", [0.0, 0.25, 1.0])
def test_compact_state(n_req, width, fallback_p):
    # Only slot[0] and slot[1] per row: same outputs and final states.
    run_case(
        n_req,
        width,
        fallback_p=fallback_p,
        compact=True,
        seed=100 + n_req * 10 + width,
    )


def test_compact_state_cuda_graph_padding():
    run_case(40, 4, pad=5, compact=True, seed=131)
