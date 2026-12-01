# GDN MTP decode with deferred state commit

The kernels are in `vllm/model_executor/layers/mamba/ops/gdn_deferred_commit_cuda.py` (the CUDA
source) and `gdn_deferred_commit.py` (build and Python API). They are enabled with
`VLLM_GDN_DEFERRED_STATE_COMMIT=1` and tested by `tests/kernels/fla/test_gdn_deferred_commit.py`.
This README records why the change exists and the measurements behind it.

## Why

With MTP, `gdn_decode_post_conv_mtp_kernel` (`csrc/gdn/fused_gdn_decode_kernel.cu`) reads the
float32 state of the last accepted position, runs the T verify tokens, and stores the full state
after **every** one of them into `slot[t]`. That is 1 read and T writes of 64 KiB per
(request, value head). Nsight Compute on Qwen3.8-27B (W4A4, MTP 3, 48 concurrent requests,
RTX PRO 6000) showed the kernel at 0.50 ms per launch, 88% of peak DRAM bandwidth and 18% SM:
memory-bound, mostly on writes that are thrown away when drafts are rejected.

## What the prototype did

The first verify token is always accepted, so only the state after it is stored, in place in
`slot[0]`. Draft tokens 1..T-1 keep their small inputs (normalised k, v, decay, beta: about
0.8 KiB per head and token against 64 KiB of state) in a per-slot replay buffer (the integration below keeps them in `slot[1]` instead). Next step, the
kernel loads `slot[0]` and replays the `accepted - 1` accepted drafts with the same arithmetic
before the new tokens. State traffic drops from 1 read + T writes to 1 read + 1 write.

The prototype's sources (a standalone extension next to a verbatim copy of the current kernel,
plus `run_proto.py` and a negative control) are in commit `0108722f70` of this branch's history.
They were removed from the tree, because geo-serving's image recipes reject any native source
(`*.cu`, `*.cuh`, ...) that differs from upstream.

## Prototype results (RTX PRO 6000 Blackwell, image `qwen38-engine:geo.1-local`, 2026-12-01)

The prototype's test checked bit-exactness against the current kernel:

- outputs on every step, and the final materialised states;
- random acceptance, variable draft counts, and 20–25% of steps taking the fallback path
  (materialise, then the current kernel);
- MTP 1–4, and 1–64 requests (including the split-V cluster path).

All ten cases were bit-exact. A negative control that broke the replay on purpose failed
(316,592 output values differ), so the test can detect a wrong replay.

The benchmark used Qwen3.8-27B heads (16 key, 48 value, head dim 128), MTP 3 with
about 2.4 tokens accepted per step, and 8 layers' states rotated so they are not L2-resident.

| Requests | Current kernel | Deferred | Speed-up | Materialise (fallback steps only) | Saved per decode step, 48 layers |
|---|---|---|---|---|---|
| 16 | 186.8 µs | 84.2 µs | 2.22× | 52.4 µs | 4.9 ms |
| 48 | 544.1 µs (1.39 TB/s) | 226.8 µs (1.33 TB/s) | 2.40× | 170.5 µs | 15.2 ms |
| 64 | 723.7 µs | 301.0 µs | 2.40× | 231.5 µs | 20.3 ms |

Both kernels run near the card's memory bandwidth. The gain is the traffic removed, not faster
arithmetic.

## Integration

**What changed**

- **Layer.** `qwen_gdn_linear_attn.py` calls the deferred decode on pure spec-decode batches. Batches
  with prefills keep the Triton path, with `materialize` before it (it writes the accepted state into
  `slot[accepted - 1]`) and `save_drafts` after it. Every step leaves the same layout: slot[0] holds
  the state after the always-accepted token, and slot[1] holds the drafts' inputs. Storing the drafts
  in slot[1] costs no extra memory. A buffer indexed by block would not fit: the state pool spans
  the whole hybrid cache.
- **Build.** The CUDA source lives in a Python module and compiles with
  `torch.utils.cpp_extension.load_inline` on first use (about 40 s, cached in
  `VLLM_GDN_DEFERRED_COMMIT_BUILD_DIR`), with the fused kernel's flags (`--use_fast_math`). Because
  setup.py never builds it, a release that installs upstream's precompiled `_C` stays unchanged,
  and geo-serving's native-source guard passes. The guard compares setup.py, csrc, cmake and every
  `*.cu`, `*.cuh` and `*.h` file with upstream. It also ships with the package without a
  package_data entry.
- **Refused at startup:**
  - prefix caching ('align' mode, whose checkpoints read the per-position slots);
  - a bfloat16 state (the fused kernel rounds it after every position, which a replay cannot
    reproduce);
  - more than 4 draft tokens.

**Tests, 2026-12-01, RTX PRO 6000, Qwen3.8-27B W4A4, MTP 3**

| Test | Result |
|---|---|
| Kernel, against upstream's own `_C` op, with the checkpoint's A_log, dt_bias and norm weight (bf16 in the checkpoint) | 37 tests bit-exact: MTP 1–4, 1–64 requests, CUDA-graph padding, fallback steps, all head ratios, gates and dtypes. The fork's 118 fused-kernel tests also pass. |
| Engine, greedy, same GPU, 48 requests prefilled in one step then pure decode | 48/48 sequences identical to baseline, decode 6.5 s → 4.9 s |
| Engine, greedy, single requests (split-V cluster path) | 12/12 identical |
| Engine, 192 × 10K-token prompts at 48 in flight (mixed batches) | Agreement with baseline equals the baseline's own run-to-run agreement (about 22/192 identical answers, 31% shared prefix). No errors or NaNs; acceptance 2.23–2.25 per step. |

Further engine checks, same day:

| Test | Result |
|---|---|
| Batches mixing prefill with decoding, async scheduling off (a deterministic schedule), 48 prompts, scored against a single-request no-MTP reference | Token 1 matches the reference 35/48 off, 37/48 on; the first 16 tokens match 14/48 off, 18/48 on. Every baseline variant measured fell in the same range (36–40 and 9–18). Long-batch decode 7.0 s → 5.8 s. |
| 96 real 10K-token prompts, chat template, greedy | No empty or degenerate answers in either arm |
| Preemption: 64 × 10K-token prompts, thinking on, cache cut to 40% of memory | 2–3 preemptions per arm; all 64 answers non-empty and non-degenerate; every thinking block closed |
| Golden suite: 172 items (AIME 2024/2025, MMLU-Pro), thinking on, temperature 1.0, up to 32K new tokens, two rounds with the GPUs swapped | Round 1: 141 off / 146 on. Round 2: 142 / 143. `paired_screen` verdict not significant both times (p = 0.27, 1.0). No errors, NaNs or tracebacks; the same acceptance. |

Throughput on the 10K-in/1K-out search load (FP8 KV, FlashInfer, 16K step, prefix caching off in
both arms, same image; flag off on GPU 0, on on GPU 1, which ran at identical speed in the identity
runs):

| Concurrency | Off (tok/s) | On (tok/s) | Gain | TPOT p50, off → on |
|---|---|---|---|---|
| 16 | 8,402 | 8,969 | +6.7% | 21.6 → 19.6 ms |
| 32 | 9,441 | 10,279 | +8.9% | 34.7 → 31.7 ms |
| 48 | 10,113 | 10,959 | +8.4% | 51.6 → 47.7 ms |
| 64 | 9,980 | 10,808 | +8.3% | 61.9 → 57.1 ms |
| 96 | 10,069 | 10,813 | +7.4% | 62.4 → 57.5 ms |

1,590 requests per arm with no failures. Most of this load is prompt processing, so a 2.4× faster
decode kernel gives about 8% end to end.

**MTP acceptance on a chat corpus (RTX PRO 6000, 2026-12-01)**

The corpus is 1,000 multi-turn UltraChat conversations (test split, 3.2 user turns on average,
prompts median 874 and p90 1,665 tokens), each cut before its last assistant turn. Served with
the Brave RTX profile flags (MTP 3, FP8 KV, FlashInfer, 16K step, prefix caching off), 48
concurrent, thinking off, 1,024 new tokens at most. Two rounds with the GPUs swapped.
Acceptance comes from the engine's `spec_decode` counters.

| Sampling | Run | Acceptance | Accepted per step | Position 1 / 2 / 3 | Wall time |
|---|---|---|---|---|---|
| temp 1.0, top-p 0.95, top-k 20 | off A / off B | 48.54% / 48.19% | 1.456 / 1.446 | 70.5/45.8/29.2 / 70.3/45.4/28.9% | 367 / 369 s |
| | on A / on B | 48.49% / 48.58% | 1.455 / 1.457 | 70.5/45.8/29.1 / 70.6/45.9/29.2% | 299 / 298 s |
| greedy | off A / off B | 56.97% / 57.09% | 1.709 / 1.713 | 78.7/55.1/37.1 / 78.7/55.4/37.2% | 331 / 328 s |
| | on A / on B | 56.97% / 57.02% | 1.709 / 1.711 | 78.5/55.2/37.2 / 78.7/55.3/37.1% | 271 / 271 s |

- **Acceptance is unchanged.** The on runs fall within the spread of the two off runs.
- **Clean:** 8,000 requests with no errors, empty answers, NaNs or tracebacks.
- **Speed:** on this decode-heavy chat load each pass takes about 18–19% less time with deferred
  commit on (on either GPU), against about 8% on the 10K-token search load.

**B300 (sm_100), verda-b300-1, 2026-12-01**

Image: the vLLM 0.34.0+geo.1 GLM serving image with this branch's Python files overlaid. Flags:
the Qwen3.8 profile's B300 settings (default attention, bf16 KV, at most 32 sequences), with
prefix caching off in both arms.

| Test | Result |
|---|---|
| Kernel tests vs upstream `_C` op | 37/37 bit-exact (the split-V cluster path is live here); 118 fused-kernel tests pass |
| Engine greedy identity, async scheduling off | 48/48 pure decode, 12/12 single requests; 29/48 for the batch with a mixed step (expected, as on RTX) |
| Throughput on the 10K-in/1K-out load, off → on | c=16: 26,538 → 26,765; c=32: 30,786 → 30,593; c=48: 30,783 → 30,588 tok/s. No measurable gain; TPOT unchanged. |

B300 has several times the memory bandwidth, so the state writes this removes are not a
bottleneck there. The change is correct on B300 but worth turning on only on bandwidth-limited
GPUs such as the RTX PRO 6000.

**H200 (sm_90), Nebius eu-west1, 2026-12-01**

Setup: the fork build (v0.34.0+geo.1 with this branch's files) serving the public
`Qwen/Qwen3.8-27B-FP8`. MTP 3, FP8 KV, default attention (FlashAttention), 16K step, prefix
caching off.

| Test | Result |
|---|---|
| Kernel tests vs upstream `_C` op | 37/37 bit-exact; 118 fused-kernel tests pass |
| Engine greedy identity, async scheduling off | 48/48 pure decode (4.8 → 4.5 s), 12/12 single requests; 21/48 for the batch with a mixed step |
| Throughput on the 10K-in/1K-out load, off → on | c=16: 10,206 → 10,313; c=32: 11,547 → 11,623; c=48: 11,920 → 12,138; c=64: 12,213 → 12,349 tok/s (+0.7% to +1.8%) |

The flag-off fork build matched stock vLLM 0.34.0 within 2% at every level. The gain follows
memory bandwidth: +8% on RTX PRO 6000 (about 1.8 TB/s), about 1% on H200 (4.8 TB/s), none on
B300.

**Not done**

- **Run-to-run reproducibility, explained (2026-12-01).** Greedy output of the *stock* engine does
  not repeat when async scheduling, the multiprocess engine core and MTP are all on, because the
  step schedule then depends on timing and the engine is not batch-invariant. bf16, W4A16 and
  W4A4 all show it, W4A4 most. Turning off any one of the three makes it reproducible. Every
  variant is equally close to a single-request reference, so none is a wrong result, and nothing
  leaks between requests. Greedy A/B tests must therefore run in-process or with async scheduling
  off; the identity results above were taken that way, or as the engine's first workload. Full
  write-up: geo-quant `docs/log/2026-12-01-served-nondeterminism-async-mtp.md`.
- **Prefix caching.** Supporting it would mean materialising before the align-mode block copies.
- **Fewer state slots.** `num_speculative_blocks = 0` would free 3 of the 4 state blocks per request,
  about 430 MiB each.
- **Output-only replay.** A ReplaySSM-style kernel that writes the state only on flush is possible;
  it would not be bit-exact.
