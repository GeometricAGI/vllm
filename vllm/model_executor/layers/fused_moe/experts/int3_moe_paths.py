# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logs which kernels serve the INT3 routed experts: Tessella, TKDSL or Humming.

Each apply path calls ``record`` with its name and the step's token count, after its
kernels launch. A replayed CUDA graph runs no Python and replays the kernels it was
captured with, so each token count is logged once per path as it is captured. For
eager calls, the first call of each path is logged at once, and each path's calls and
token counts at most every ``SUMMARY_INTERVAL_S``, when a call arrives.

Every capture restarts the eager record, and no first call is logged within
``CAPTURE_QUIET_S`` of a capture, so the warm-up runs vLLM makes before capturing each
size are neither counted nor logged. The profile run before any capture is.
"""

import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SUMMARY_INTERVAL_S = 60.0
CAPTURE_QUIET_S = 10.0

_captured: set[tuple[str, int]] = set()
_seen: set[str] = set()
_eager: dict[str, list[int]] = {}
_last: list[float | None] = [None]
_last_capture = [float("-inf")]


def summary() -> str:
    """Describe the eager calls since the last summary, and reset their counts.

    Returns:
        Each path's calls and token counts.

    """
    text = "; ".join(
        f"{path} {calls} calls (m {low if low == high else f'{low}-{high}'})"
        for path, (calls, low, high) in sorted(_eager.items())
    )
    _eager.clear()
    return text


def record(path: str, m: int) -> None:
    """Count one apply call served by a path, and log when due.

    Args:
        path: The path's name, e.g. ``tessella-decode`` or ``humming``.
        m: The step's token count.

    """
    if torch.compiler.is_compiling():
        return
    now = time.monotonic()
    if torch.cuda.is_current_stream_capturing():
        _seen.clear()
        _eager.clear()
        _last[0] = None
        _last_capture[0] = now
        if (path, m) not in _captured:
            _captured.add((path, m))
            logger.info("INT3 MoE: m=%d is captured into a CUDA graph with %s", m, path)
        return
    counts = _eager.setdefault(path, [0, m, m])
    counts[0] += 1
    counts[1] = min(counts[1], m)
    counts[2] = max(counts[2], m)
    if path not in _seen and now - _last_capture[0] >= CAPTURE_QUIET_S:
        _seen.add(path)
        logger.info("INT3 MoE: %s serves its first eager call (m=%d)", path, m)
    if _last[0] is None:
        _last[0] = now
    elif now - _last[0] >= SUMMARY_INTERVAL_S:
        elapsed, _last[0] = now - _last[0], now
        logger.info("INT3 MoE eager calls, last %.0fs: %s", elapsed, summary())
