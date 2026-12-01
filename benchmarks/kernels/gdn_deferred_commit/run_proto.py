"""Bit-exactness test and microbenchmark: deferred-commit GDN MTP decode vs the fork's kernel.

Usage: python run_proto.py test|bench
"""
import os
import sys
import time

import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
ext = load(
    "gdn_proto",
    [os.path.join(HERE, "gdn_proto.cu")],
    extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a",
                       "--expt-relaxed-constexpr"],
    extra_cflags=["-O3", "-std=c++20"],
    verbose=False,
)

H, HV, D = 16, 48, 128  # Qwen3.8-27B linear-attention heads (tp=1)
DEV = "cuda"


class Layer:
    """One layer's state pool: slot 0 is the null block, each request owns `width` slots."""

    def __init__(self, n_req, width, gen):
        self.n_req, self.width = n_req, width
        n_slots = 1 + n_req * width
        self.state = (torch.randn(n_slots, HV, D, D, generator=gen, device=DEV) * 0.05)
        self.idx = (1 + torch.arange(n_req * width, device=DEV, dtype=torch.int32)).view(n_req, width)
        cap = width - 1
        self.rk = torch.zeros(n_slots, HV, cap, D, device=DEV)
        self.rv = torch.zeros(n_slots, HV, cap, D, device=DEV, dtype=torch.bfloat16)
        self.rdb = torch.zeros(n_slots, HV, cap, 2, device=DEV)
        self.count = torch.full((n_slots, HV), -1, device=DEV, dtype=torch.int32)
        self.a_log = torch.log(torch.rand(HV, generator=gen, device=DEV) * 15 + 1)
        self.dt_bias = torch.randn(HV, generator=gen, device=DEV)
        self.norm_w = torch.rand(D, generator=gen, device=DEV) + 0.5

    def clone_state(self):
        return self.state.clone()

    def replay(self):
        return self.rk, self.rv, self.rdb, self.count


def make_inputs(lens, gen):
    total = int(sum(lens))
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=DEV, dtype=torch.int32)
    mixed = torch.randn(total, 2 * H * D + HV * D, generator=gen, device=DEV).bfloat16()
    a = torch.randn(total, HV, generator=gen, device=DEV).bfloat16()
    b = torch.randn(total, HV, generator=gen, device=DEV).bfloat16()
    gate = torch.randn(total, HV, D, generator=gen, device=DEV).bfloat16()
    return cu, mixed, a, b, gate


def run_ref(L, state, acc, cu, mixed, a, b, gate, split):
    out = torch.empty(mixed.size(0), HV, D, device=DEV, dtype=torch.bfloat16)
    ext.ref_decode(mixed, a, b, L.a_log, L.dt_bias, L.idx, cu, acc, state, gate, L.norm_w, out,
                   D ** -0.5, 1e-6, split)
    return out


def run_def(L, state, acc, cu, mixed, a, b, gate, split):
    out = torch.empty(mixed.size(0), HV, D, device=DEV, dtype=torch.bfloat16)
    ext.deferred_decode(mixed, a, b, L.a_log, L.dt_bias, L.idx, cu, acc, state, *L.replay(), gate,
                        L.norm_w, out, D ** -0.5, 1e-6, split)
    return out


def test_case(n_req, width, steps, split, fallback_p, var_len, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    L = Layer(n_req, width, gen)
    ref_state = L.clone_state()
    def_state = L.state  # deferred kernel works on L.state with L's replay buffers
    acc = torch.ones(n_req, device=DEV, dtype=torch.int32)
    n_fallback = 0
    for step in range(steps):
        if var_len:
            lens = torch.randint(1, width + 1, (n_req,), generator=gen, device=DEV).tolist()
        else:
            lens = [width] * n_req
        cu, mixed, a, b, gate = make_inputs(lens, gen)
        out_ref = run_ref(L, ref_state, acc, cu, mixed, a, b, gate, split)
        if torch.rand(1, generator=gen, device=DEV).item() < fallback_p:
            # A batch with prefills: materialise, then the per-position path runs.
            n_fallback += 1
            ext.materialize(L.idx, acc, def_state, *L.replay())
            out_def = run_ref(L, def_state, acc, cu, mixed, a, b, gate, split)
        else:
            out_def = run_def(L, def_state, acc, cu, mixed, a, b, gate, split)
        torch.cuda.synchronize()
        if not torch.equal(out_ref.view(torch.int16), out_def.view(torch.int16)):
            diff = (out_ref.float() - out_def.float()).abs()
            return f"FAIL step {step}: outputs differ (max {diff.max().item():.3g}, {int((diff > 0).sum())} values)"
        lens_t = torch.tensor(lens, device=DEV, dtype=torch.int32)
        acc = torch.minimum(torch.randint(1, width + 1, (n_req,), generator=gen, device=DEV,
                                          dtype=torch.int32), lens_t)
    # Final states: materialise, then slot[accepted - 1] must match bit for bit.
    ext.materialize(L.idx, acc, def_state, *L.replay())
    torch.cuda.synchronize()
    rows = torch.arange(n_req, device=DEV)
    src = L.idx[rows, (acc - 1).long()].long()
    if not torch.equal(ref_state[src].view(torch.int32), def_state[src].view(torch.int32)):
        d = (ref_state[src] - def_state[src]).abs().max().item()
        return f"FAIL final state differs (max {d:.3g})"
    finite = torch.isfinite(def_state[src]).all().item()
    return f"ok ({steps} steps, {n_fallback} fallback steps, state finite={finite})"


def test():
    cases = [
        # n_req, width, steps, split (0 = auto), fallback_p, var_len
        (48, 4, 40, 0, 0.0, False),
        (48, 4, 40, 0, 0.25, False),
        (64, 4, 30, 0, 0.25, True),
        (3, 4, 30, 0, 0.25, True),   # auto split 2 on 188 SMs
        (1, 4, 30, 0, 0.25, True),   # auto split 4
        (8, 4, 30, 2, 0.2, True),
        (8, 4, 30, 4, 0.2, True),
        (16, 3, 30, 0, 0.2, True),   # MTP 2
        (16, 5, 30, 0, 0.2, True),   # MTP 4: 4 pending + 5 new = 9 tokens
        (16, 2, 30, 1, 0.2, True),   # MTP 1
    ]
    failed = 0
    for i, c in enumerate(cases):
        r = test_case(*c, seed=1000 + i)
        failed += r.startswith("FAIL")
        print(f"n_req={c[0]:3d} width={c[1]} split={c[3]} fallback={c[4]} var_len={c[5]}: {r}", flush=True)
    print("ALL BIT-EXACT" if not failed else f"{failed} CASES FAILED")
    return failed


def bench():
    n_req, width, n_layers, iters = int(os.environ.get("N_REQ", 48)), 4, 8, 200
    gen = torch.Generator(device=DEV).manual_seed(7)
    layers = [Layer(n_req, width, gen) for _ in range(n_layers)]
    for L in layers:
        L.state.mul_(0.0)
    cu, mixed, a, b, gate = make_inputs([width] * n_req, gen)
    # Acceptance like the measured MTP-3 runs (about 2.5 tokens per step).
    probs = torch.tensor([0.2, 0.3, 0.3, 0.2])
    acc = (torch.multinomial(probs, n_req, replacement=True, generator=torch.Generator().manual_seed(1)) + 1)
    acc = acc.to(DEV, torch.int32)
    print(f"requests {n_req}, verify tokens {width}, mean accepted {acc.float().mean().item():.2f}, "
          f"{n_layers} layers rotated so state is not L2-resident")

    def timed(fn):
        for i in range(20):
            fn(layers[i % n_layers])
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for i in range(iters):
            fn(layers[i % n_layers])
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000 / iters

    ones = torch.ones_like(acc)
    t_ref = timed(lambda L: run_ref(L, L.state, acc, cu, mixed, a, b, gate, 0))
    # Steady deferred state: every slot holds drafts.
    for L in layers:
        L.count.fill_(width - 1)
    t_def = timed(lambda L: run_def(L, L.state, acc, cu, mixed, a, b, gate, 0))
    t_def1 = timed(lambda L: run_def(L, L.state, ones, cu, mixed, a, b, gate, 0))
    for L in layers:
        L.count.fill_(width - 1)
    t_mat = timed(lambda L: (ext.materialize(L.idx, acc, L.state, *L.replay()), L.count.fill_(width - 1)))
    state_mb = n_req * HV * D * D * 4 / 1e6
    print(f"current kernel      {t_ref:8.1f} us  (state traffic {state_mb * (1 + width):.0f} MB -> {state_mb * (1 + width) / t_ref:.2f} TB/s)")
    print(f"deferred, replaying {t_def:8.1f} us  (state traffic {state_mb * 2:.0f} MB -> {state_mb * 2 / t_def:.2f} TB/s)  {t_ref / t_def:.2f}x")
    print(f"deferred, all a=1   {t_def1:8.1f} us  {t_ref / t_def1:.2f}x")
    print(f"materialise (fallback steps only, includes a count fill) {t_mat:8.1f} us")
    print(f"per decode step over 48 layers: current {t_ref * 48 / 1e3:.1f} ms, deferred {t_def * 48 / 1e3:.1f} ms, "
          f"saves {(t_ref - t_def) * 48 / 1e3:.1f} ms")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), flush=True)
    sys.exit(test() if sys.argv[1] == "test" else bench())
