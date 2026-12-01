# GDN MTP decode with deferred state commit (prototype)

A standalone prototype, built next to a verbatim copy of the current kernel so the two can be
compared bit for bit. It is not wired into vLLM yet; see "Integration" below.

## Why

With MTP, `gdn_decode_post_conv_mtp_kernel` (`csrc/gdn/fused_gdn_decode_kernel.cu`) reads the
float32 state of the last accepted position, runs the T verify tokens, and stores the full state
after **every** one of them into `slot[t]`. That is 1 read and T writes of 64 KiB per
(request, value head). Nsight Compute on Qwen3.8-27B (W4A4, MTP 3, 48 concurrent requests,
RTX PRO 6000) showed the kernel at 0.50 ms per launch, 88% of peak DRAM bandwidth and 18% SM:
memory-bound, mostly on writes that are thrown away when drafts are rejected.

## What the prototype does

The first verify token is always accepted, so only the state after it is stored, in place in
`slot[0]`. Draft tokens 1..T-1 keep their small inputs (normalised k, v, decay, beta: about
0.8 KiB per head and token against 64 KiB of state) in a per-slot replay buffer. Next step, the
kernel loads `slot[0]` and replays the `accepted - 1` accepted drafts with the same arithmetic
before the new tokens. State traffic drops from 1 read + T writes to 1 read + 1 write.

`replay_count[slot, head]` records what `slot[0]` holds: `>= 0` means deferred (that many drafts
are buffered), `< 0` means materialised (the current layout, `slot[accepted - 1]` holds the
state). `gdn_materialize_kernel` replays into `slot[accepted - 1]` and marks the slot
materialised; any path that expects the current layout must run it first.

## Results (RTX PRO 6000 Blackwell, image `qwen38-engine:geo.1-local`, 2026-12-01)

`python run_proto.py test` checks bit-exactness against the current kernel:

- outputs on every step, and the final materialised states;
- random acceptance, variable draft counts, and 20–25% of steps taking the fallback path
  (materialise, then the current kernel);
- MTP 1–4, and 1–64 requests (including the split-V cluster path).

All ten cases are bit-exact. `control.py` breaks the replay on purpose and the test fails
(316,592 output values differ), so the test can detect a wrong replay.

`python run_proto.py bench` uses Qwen3.8-27B heads (16 key, 48 value, head dim 128), MTP 3 with
about 2.4 tokens accepted per step, and 8 layers' states rotated so they are not L2-resident.

| Requests | Current kernel | Deferred | Speed-up | Materialise (fallback steps only) | Saved per decode step, 48 layers |
|---|---|---|---|---|---|
| 16 | 186.8 µs | 84.2 µs | 2.22× | 52.4 µs | 4.9 ms |
| 48 | 544.1 µs (1.39 TB/s) | 226.8 µs (1.33 TB/s) | 2.40× | 170.5 µs | 15.2 ms |
| 64 | 723.7 µs | 301.0 µs | 2.40× | 231.5 µs | 20.3 ms |

Both kernels run near the card's memory bandwidth. The gain is the traffic removed, not faster
arithmetic.

## Integration (not done)

1. **Replay buffers in the cache spec.** They are per layer and indexed by the request's state
   block, so they belong in the GDN layer's Mamba state shapes (allocated per block, moved with
   it), not in side tensors.
2. **Batches with prefills.** The fused CUDA kernel runs only for pure spec-decode batches. Other
   batches use the Triton `fused_sigmoid_gating_delta_rule_update`, which expects the current
   layout. Either materialise first (about 170 µs per layer at 48 requests, about 8 ms per mixed
   step), or, better, send the spec decodes of a mixed batch through the fused kernel too.
3. **Prefix caching (align mode).** The block-boundary copies in `vllm/v1/worker/mamba_utils.py`
   read `slot[accepted - 1]`. Either materialise before them, or allow deferred mode only with
   prefix caching off. The 10K-prompt workload measured the same throughput with prefix caching
   off.
4. **Fewer state slots (follow-up).** Once nothing reads `slot[1..T-1]`, `num_speculative_blocks`
   can go to 0, as upstream ReplaySSM does for Mamba2. That frees 3 of the 4 state blocks per
   request (about 430 MiB per request for Qwen3.8-27B), which is room for more concurrent
   requests.
5. **Output-only replay (follow-up, not bit-exact).** The delta rule is linear in the checkpoint
   state, so each output is `S0^T w_t + c_t`, where `w_t` and `c_t` come from the buffered inputs
   alone. A ReplaySSM-style kernel could then read the checkpoint once per step and write it only
   on flush, every B tokens. Its arithmetic order differs from the sequential kernel, so it needs
   a quality check rather than a bit-exact one.
