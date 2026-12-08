# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logs which kernels serve the INT3 routed experts: Tessella, TKDSL or Humming.

Each apply path calls ``record`` with its name and the step's token count. The first
call of each path is logged at once. After that, a summary at most every
``SUMMARY_INTERVAL_S`` lists the eager calls of each path since the last summary,
and the token counts each path was captured into CUDA graphs with. A replayed graph
runs no Python, so a captured size is reported once, not per replay.
"""

import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SUMMARY_INTERVAL_S = 60.0

_seen: set[str] = set()
_eager: dict[str, list[int]] = {}
_captured: dict[str, set[int]] = {}
_state = {"last": time.monotonic(), "captured_changed": False}


def _ranges(sizes: set[int]) -> str:
    """Compress token counts into ranges.

    Args:
        sizes: The token counts.

    Returns:
        The counts as comma-separated runs, e.g. ``1-8, 16``.

    """
    runs: list[list[int]] = []
    for size in sorted(sizes):
        if runs and size == runs[-1][1] + 1:
            runs[-1][1] = size
        else:
            runs.append([size, size])
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in runs)


def summary() -> str:
    """Describe the calls recorded since the last summary, and reset the eager counts.

    Returns:
        The summary line.

    """
    parts = [
        f"{path} {calls} calls (m {low if low == high else f'{low}-{high}'})"
        for path, (calls, low, high) in sorted(_eager.items())
    ]
    text = "eager: " + ("; ".join(parts) if parts else "none")
    if _state["captured_changed"]:
        captured = "; ".join(
            f"{path} m {_ranges(sizes)}" for path, sizes in sorted(_captured.items())
        )
        text += f" | CUDA graphs captured: {captured}"
    _eager.clear()
    _state["captured_changed"] = False
    return text


def record(path: str, m: int) -> None:
    """Count one apply call served by a path, and log when due.

    Args:
        path: The path's name, e.g. ``tessella-decode`` or ``humming``.
        m: The step's token count.

    """
    if torch.compiler.is_compiling():
        return
    if torch.cuda.is_current_stream_capturing():
        sizes = _captured.setdefault(path, set())
        if m not in sizes:
            sizes.add(m)
            _state["captured_changed"] = True
    else:
        counts = _eager.setdefault(path, [0, m, m])
        counts[0] += 1
        counts[1] = min(counts[1], m)
        counts[2] = max(counts[2], m)
    if path not in _seen:
        _seen.add(path)
        logger.info("INT3 MoE: %s serves its first step (m=%d)", path, m)
    now = time.monotonic()
    if now - _state["last"] >= SUMMARY_INTERVAL_S:
        elapsed, _state["last"] = now - _state["last"], now
        logger.info("INT3 MoE kernels, last %.0fs: %s", elapsed, summary())
