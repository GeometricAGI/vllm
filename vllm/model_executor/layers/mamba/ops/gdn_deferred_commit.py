# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN MTP decode with deferred state commit (``VLLM_GDN_DEFERRED_STATE_COMMIT=1``).

The fused MTP decode kernel stores the full recurrent state after every verify
token into ``slot[t]``. With deferred commit the state is stored once, after the
first verify token (always accepted), into ``slot[0]``; the drafts' inputs go to
``slot[1]`` and the next step replays the accepted ones. Every step leaves that
layout, including steps that take the Triton spec-decode path, which
:func:`materialize` prepares and :func:`save_drafts` closes.

Since only ``slot[0]`` and ``slot[1]`` are used, deferred commit allocates just
those two state blocks per request by default (``VLLM_GDN_DEFERRED_COMPACT_STATE``,
set it to 0 for one block per position); the other columns of a row are the null
block, which the kernels and the Triton path neither read nor write.

The kernels' CUDA source is in ``gdn_deferred_commit_cuda.py`` and is compiled on
first use with ``torch.utils.cpp_extension.load_inline`` (cached in
``VLLM_GDN_DEFERRED_COMMIT_BUILD_DIR``, default ``~/.cache/vllm/gdn_deferred_commit``),
so a release that runs upstream's precompiled ``_C`` stays unchanged.
"""

import os
from functools import cache
from pathlib import Path

import torch

MAX_DRAFT_TOKENS = 4  # 2 * (drafts + 1) - 1 <= 9 tokens per step


@cache
def _ext():
    from torch.utils.cpp_extension import load_inline

    from vllm.model_executor.layers.mamba.ops.gdn_deferred_commit_cuda import (
        CUDA_SOURCE,
    )

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    build_dir = (
        Path(
            os.environ.get(
                "VLLM_GDN_DEFERRED_COMMIT_BUILD_DIR",
                Path.home() / ".cache" / "vllm" / "gdn_deferred_commit",
            )
        )
        / f"sm{arch}"
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name=f"vllm_gdn_deferred_commit_sm{arch}",
        cpp_sources="",  # the CUDA source defines its own Python bindings
        cuda_sources=[CUDA_SOURCE],
        # Same math flags as the fused kernel (CMakeLists.txt: --use_fast_math),
        # which the bit-exactness against it depends on.
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--use_fast_math",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )


def load() -> None:
    """Compile (or load the cached build) now, so a failure surfaces at startup."""
    _ext()


def decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    norm_eps: float,
    output_gate_activation: str = "silu",
    split_v: int = 0,
) -> torch.Tensor:
    """Drop-in for ``ops.fused_gdn_decode_post_conv_mtp`` under deferred commit."""
    _ext().decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        state,
        output_gate,
        norm_weight,
        out,
        scale,
        norm_eps,
        output_gate_activation,
        split_v,
    )
    return out


def materialize(
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state: torch.Tensor,
    in_place: bool = False,
) -> None:
    """Write the last accepted state where the Triton path reads it.

    Into ``slot[accepted - 1]``, or with ``in_place`` back into ``slot[0]`` for
    the compact layout (``VLLM_GDN_DEFERRED_COMPACT_STATE``), whose rows keep only
    ``slot[0]`` and ``slot[1]``; the Triton path then reads ``slot[0]``.
    """
    _ext().materialize(state_indices, num_accepted_tokens, state, in_place)


def save_drafts(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
) -> None:
    """After the Triton path, store the window's drafts in ``slot[1]``."""
    _ext().save_drafts(
        mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, state
    )
