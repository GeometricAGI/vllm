# MTP (Multi-Token Prediction)

MTP is a speculative decoding method where the target model includes native
multi-token prediction capability. Unlike draft-model-based methods, you do not
need to provide a separate draft model.

MTP is useful when:

- Your model natively supports MTP.
- You want model-based speculative decoding with minimal extra configuration.

## Gemma 4 Assistant Models

Gemma 4 assistant checkpoints use vLLM's Gemma 4 MTP path. They are not generic
draft models, even though they are passed through the `model` field in
`--speculative-config`.

Use `"method": "mtp"` when serving Gemma 4 with an assistant checkpoint:

```bash
vllm serve google/gemma-4-E2B-it \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --speculative-config '{"method":"mtp","model":"gg-hf-am/gemma-4-E2B-it-assistant","num_speculative_tokens":1}'
```

The E2B, E4B, 12B, 26B-A4B, and 31B Gemma 4 IT assistant checkpoints are supported.
Tower-based variants use `model_type: gemma4_assistant` and the encoder-free
Gemma 4 Unified variant (12B) uses `model_type: gemma4_unified_assistant`.
vLLM maps both to `Gemma4MTPModel` internally and wires the assistant layers
to share KV cache with the target model.

If an older vLLM release logs `SpeculativeConfig(method='draft_model', ...)`
for a Gemma 4 assistant checkpoint, that release is treating the assistant as a
generic draft model and may fail during initialization for multimodal Gemma 4
targets. Upgrade to a version with Gemma 4 MTP support instead.

## Offline Example

```python
from vllm import LLM, SamplingParams

prompts = ["The future of AI is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

llm = LLM(
    model="XiaomiMiMo/MiMo-7B-Base",
    tensor_parallel_size=1,
    speculative_config={
        "method": "mtp",
        "num_speculative_tokens": 1,
    },
)
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

## Online Example

```bash
vllm serve XiaomiMiMo/MiMo-7B-Base \
    --tensor-parallel-size 1 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
```

## Gated DeltaNet Models: Deferred State Commit

Hybrid models with Gated DeltaNet linear attention (Qwen3-Next, Qwen3.5 and
later hybrids) keep a float32 recurrent state per request. During MTP
verification the fused decode kernel stores that state after every verify
token, one slot per position, so the next step can resume from whichever token
was the last accepted one. With `num_speculative_tokens: 3` that is four full
state writes per request per step, and on bandwidth-bound GPUs those writes
dominate the decode kernel.

`VLLM_GDN_DEFERRED_STATE_COMMIT=1` changes this: the state is stored once, after
the first verify token (always accepted), and the drafts' inputs are kept
instead; the next step replays the accepted drafts before its own tokens. The
result is bit-exact with the fused kernel.

```bash
VLLM_GDN_DEFERRED_STATE_COMMIT=1 vllm serve <qwen3.x-hybrid-checkpoint> \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --no-enable-prefix-caching
```

Requirements, checked at startup (the server refuses to start otherwise):

- A float32 recurrent state (the default; a bfloat16 state cannot be replayed
  bit-exactly).
- At most 4 speculative tokens.
- The fused CUDA GDN decode kernel (`VLLM_GDN_DECODE_KERNEL=cuda`, the
  default).
- Prefix caching off: Mamba "align" mode reads the per-position state slots
  that deferred commit no longer writes.
- A CUDA GPU. The kernels are compiled from source on first start with
  `torch.utils.cpp_extension.load_inline`, so the runtime environment needs
  `nvcc` and the CUDA headers. The build is cached in
  `VLLM_GDN_DEFERRED_COMMIT_BUILD_DIR` (default
  `~/.cache/vllm/gdn_deferred_commit`); mount or persist that directory to
  skip the compile on later starts.

Where it helps: GPUs where the state writes are the bottleneck. On an RTX PRO
6000 (sm_120) with Qwen3.8-27B and MTP 3 the GDN decode kernel went from 544 to
227 µs, and end-to-end throughput rose 8% on 10:1 input:output traffic and 5%
on 16:1. On B300 (sm_100) and H200 (sm_90) it is bit-exact but gives no
meaningful gain (0–2%), so leave it off there. It is off by default.

Deferred commit also needs less KV cache memory. Without it, each running
request reserves one recurrent-state block per verify position in every GDN
layer group (`num_speculative_tokens + 1` blocks). Deferred commit reads and
writes only two of them, the committed state and the drafts' inputs, so it
reserves just those two; the other positions point at the null block. This is
on whenever deferred commit is on (`VLLM_GDN_DEFERRED_COMPACT_STATE=0` restores
one block per position). On the RTX PRO 6000 with Qwen3.8-27B, MTP 3 and an
FP8 KV cache it raised the KV cache from 1.12M to 1.36M tokens and maximum
concurrency at 32K context from 34.3 to 41.6 requests, and throughput rose
11–18% on 1K-in/1K-out traffic at 96–128 concurrent requests and 3–4% on 16:1
traffic at 64–80.

## Notes

- MTP only works for model families that support MTP in vLLM.
- `num_speculative_tokens` controls speculative depth. A small value like `1`
  is a good default to start with.
- If your model does not support MTP, use another method such as EAGLE or draft
  model speculation.
- When the MTP head shares the target's unquantized lm_head (most MTP models),
  `"draft_lm_head_quantization": "fp8"` or `"nvfp4"` in `--speculative-config`
  gives the drafter a quantized copy of that head (Model Runner V2). The target
  still verifies with its own head, so outputs are unchanged; only the
  acceptance length can move. It helps most on bandwidth-bound GPUs with a
  large vocabulary. The copy costs about one byte (FP8) or 0.56 bytes (NVFP4)
  per lm_head weight, e.g. 0.6 or 0.35 GiB for a 248k x 2560 head; it is
  counted in the model weights, so with `--kv-cache-memory-bytes` leave room
  for it.
