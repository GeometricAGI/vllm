"""INT3 (group 128) routed experts of DeepSeek-V4.1-Flash (32 of 40 layers): Tessella decode path up to 192 tokens.

The original is the branch's current HummingIndexedExperts.apply, #67/#78's v3 (fused_humming_moe_tkdsl_v3.apply),
installed at CALL_SITE by the INT3 wiring in lattice_wiring/. m <= 128: v3's TKDSL decode kernels (prep, INT3 gate/up
grouped GEMV 5120 -> 4608, clamped SwiGLU, INT3 down grouped GEMV 2304 -> 5120 with the top-k weight, f32 -> bf16).
m > 128: #54's apply (fused_humming_moe_tkdsl.apply: Humming up to 8447 tokens, its tcgen05 prefill path above).
The engine schedules up to 32 x 6 = 192 tokens per decode step (5 DSpark drafts), but adaptive verification verifies
a confidence-sized subset of the drafts, so the experts mostly receive m <= 128 (the profile shows v3, not Humming,
on those steps). Weights follow what the expert layer receives: most on 65-128; 129-192 kept with a smaller weight
for correctness (they matter once suffix decoding adds drafts). The new apply must call #54's apply unchanged above
192 tokens.
"""
import torch
from lattice_kernel_harness import Case, close_within_noise
from lattice_kernel_harness.module import ModuleTask, setup_vllm
from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe_tkdsl_v3 as _v3

E, TOPK, HIDDEN, INTER, GROUP = 384, 6, 5120, 2304, 128
SWIGLU_LIMIT = 10.0
MAX_TOKENS = 16384  # engine max_num_batched_tokens
SPEC = 6            # tokens per request in a DSpark verify step (1 + 5 drafts)

CALL_SITE = "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe:HummingIndexedExperts.apply"

# Profile token counts (b300x1, 5 DSpark drafts, 32 concurrent, 10k-token prompts) are the SCHEDULED counts: 192,
# the ramp 36-186, mixed chunks 2024/4282/8372/16384. With adaptive verification the experts mostly see 65-128, so
# that range carries ~70% of the weight (65 odd, 112 fills the range); 129-192 ~8% (correctness, future drafts);
# 1-60 ~7% (1 and 17 test the tails); mixed chunks ~9% (they go to #54's apply unchanged).
TOKEN_COUNTS = (1, 17, 36, 60, 65, 72, 78, 96, 108, 112, 120, 128, 129, 138, 144, 160, 176, 180, 186, 192,
                2024, 4282, 8372, 16384)
WEIGHTS = {1: 0.005, 17: 0.005, 36: 0.02, 60: 0.03,
           65: 0.06, 72: 0.07, 78: 0.08, 96: 0.10, 108: 0.10, 112: 0.08, 120: 0.10, 128: 0.10,
           129: 0.01, 138: 0.01, 144: 0.01, 160: 0.005, 176: 0.005, 180: 0.01, 186: 0.01, 192: 0.02,
           2024: 0.02, 4282: 0.05, 8372: 0.005, 16384: 0.015}
# Padded batches as the engine sends them: rows padded up to a CUDA-graph size get expert id -1 and weight 0
# (VLLM_MOE_SKIP_PADDING); capture warm-up runs batches that are all padding. (m, padded rows, weight).
PADDED = ((1, 1, 0.002), (96, 8, 0.01), (128, 24, 0.04), (192, 6, 0.01), (192, 192, 0.002))

_CACHE = {}


def _build_experts(seed):
    """The INT3 experts exactly as CompressedTensorsWNA16MoEMethod builds them on the Humming backend."""
    from compressed_tensors.quantization import QuantizationArgs
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType)
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import _humming_wna16_weight_schema
    from vllm.model_executor.layers.quantization.utils.humming import (
        convert_to_humming_moe_kernel_format, get_humming_moe_quant_config)

    moe = FusedMoEConfig(
        num_experts=E, experts_per_token=TOPK, hidden_dim=HIDDEN, intermediate_size=INTER,
        num_local_experts=E, num_logical_experts=E, activation=MoEActivation.SILU, device="cuda",
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16, max_num_tokens=MAX_TOKENS, swiglu_limit=SWIGLU_LIMIT)
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    layer = torch.nn.Module()
    layer.moe_config = moe
    layer.params_dtype = torch.bfloat16
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.swiglu_limit = SWIGLU_LIMIT

    def param(name, t):
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))

    with torch.device("cuda"):
        # compressed-tensors pack-quantized INT3: [E, N, K*3/32] int32; any bit pattern is a valid code.
        for name, n, k in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
            param(f"{name}_weight_packed", torch.randint(
                -(2 ** 31), 2 ** 31 - 1, (E, n, k * 3 // 32), generator=g, dtype=torch.int32))
            scale = 0.005 + 0.01 * torch.rand(E, n, k // GROUP, generator=g)
            param(f"{name}_weight_scale", scale.to(torch.bfloat16))
            param(f"{name}_weight_shape", torch.tensor([float(n), float(k)]).expand(E, 2).contiguous())
    qargs = QuantizationArgs(num_bits=3, type="int", symmetric=True, strategy="group", group_size=GROUP)
    convert_to_humming_moe_kernel_format(layer, quant_config=_humming_wna16_weight_schema(qargs))
    quant_config = get_humming_moe_quant_config(layer, gemm1_clamp_limit=SWIGLU_LIMIT)
    experts = HummingIndexedExperts(moe_config=moe, quant_config=quant_config)
    return experts, layer.w13_weight, layer.w2_weight, layer


def _routing(m, g):
    """Top-6 routing like a DSpark verify step: ceil(m/6) requests of 6 consecutive rows. Each layer has a skewed
    expert popularity; each request has its own 6 favoured experts (drawn from that skew), so its rows share most of
    their top-6 and popular experts collect many picks (several 4-token passes in v3)."""
    nreq = (m + SPEC - 1) // SPEC
    skew = torch.randn(E, generator=g)  # per-layer expert popularity
    u = torch.rand(nreq, E, generator=g).clamp_(1e-6, 1 - 1e-6)
    base = (skew + -torch.log(-torch.log(u))).topk(TOPK, dim=-1).indices
    bonus = torch.zeros(nreq, E).scatter_(1, base, 4.0)
    req = torch.arange(m) // SPEC
    scores = skew + bonus[req] + torch.randn(m, E, generator=g)
    topk_weights, topk_ids = torch.softmax(scores, dim=-1).topk(TOPK, dim=-1)
    topk_weights = (topk_weights / topk_weights.sum(-1, keepdim=True)).contiguous()
    return topk_weights, topk_ids.to(torch.int32).contiguous()


def make_inputs(case, seed):
    """The experts module (built once per seed) and what FusedMoEKernel passes apply() at m tokens: a separate
    (m, 5120) bf16 output, bf16 hidden states, top-6 routing (fp32 weights, int32 ids) over 384 experts, and
    workspaces sized by workspace_shapes(m). The last `pad` rows are padding: expert id -1 and weight 0."""
    setup_vllm()
    import vllm.forward_context as fc
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    if not fc.is_forward_context_available():
        fc._forward_context = fc.ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    if seed not in _CACHE:
        _CACHE.clear()
        _CACHE[seed] = _build_experts(seed)
    experts, w1, w2, _layer = _CACHE[seed]
    m = case.params["m"]
    g = torch.Generator(device="cuda")
    g.manual_seed(seed * 1000003 + m)
    with torch.device("cuda"):
        x = torch.randn(m, HIDDEN, generator=g, dtype=torch.bfloat16)
        topk_weights, topk_ids = _routing(m, g)
        pad = min(case.params.get("pad", 0), m)
        if pad:
            topk_ids[m - pad:] = -1
            topk_weights[m - pad:] = 0
        ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
            m, INTER, HIDDEN, TOPK, E, E, None, MoEActivation.SILU)
        workspace13 = torch.zeros(ws1_shape, dtype=torch.bfloat16)
        workspace2 = torch.zeros(ws2_shape, dtype=torch.bfloat16)
        output = torch.zeros(out_shape, dtype=torch.bfloat16)
    args = (experts, output, x, w1, w2, topk_weights, topk_ids, MoEActivation.SILU, E, None, None,
            None, workspace13, workspace2, None, False)
    return args, {}


def state(args, kwargs):
    """What a call must leave right: only `output` (workspace contents are scratch, free to differ)."""
    return (args[1],)


def _tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (tuple, list)):
        return [t for y in x for t in _tensors(y)]
    return []


def compare(candidate, reference, case):
    """`output` (bf16, m x 5120) must match the branch's current apply within that original's own run-to-run noise.

    The original's decode GEMVs (v3, and #54's) accumulate split-K / stream-K partials with f32 atomics, so it is not
    deterministic run to run: two identical calls differ by up to 0.0625 at 56 tokens and 0.25 at 8,283 tokens, with
    4-20 elements outside rtol/atol 2e-2. So: close_within_noise with rtol = atol = 2e-2, at most 0.1% of elements
    outside that, no element off by more than 0.5, and relative L2 error of the whole output at most 1e-2. A
    systematic error (wrong expert, wrong scale group, missing clamp, a padded row counted, a pick past the old
    128-pick capacity dropped) fails the L2 bound. Only real rows are compared: the engine drops the padded rows.
    """
    m = case.params["m"]
    real = m - min(case.params.get("pad", 0), m)
    c = [t[:real] for t in _tensors(candidate)]
    r = [t[:real] for t in _tensors(reference)]
    if len(c) != len(r):
        return [f"expected {len(r)} tensors, got {len(c)}"]
    failures = []
    for i, (a, b) in enumerate(zip(c, r)):
        if real == 0:
            continue  # all padding: nothing to compare; the case checks that the call runs
        failures += close_within_noise(a, b, f"output[{i}]", rtol=2e-2, atol=2e-2, max_outlier_fraction=1e-3,
                                       max_outlier_error=0.5, max_relative_error=1e-2)
    return failures


# The engine's apply today: v3's apply (#67/#78), installed at CALL_SITE by the INT3 wiring.
baseline = _v3.apply


def _offset_binary_int3(experts):
    """The kernels decode offset-binary uint3 codes (c - 4). Humming recodes a layer with no code 0 as
    sign-magnitude (same packed width), which they would misread, so such a layer stays on the original."""
    ok = experts.__dict__.get("_lattice_offset_binary_int3")
    if ok is None:
        qc = experts.quant_config
        ok = all(str(getattr(getattr(qc, f"{w}_humming_config", None), "b_dtype", None)) == "uint3"
                 for w in ("w1", "w2"))
        experts._lattice_offset_binary_int3 = ok
    return ok


def wire(function, original, call_site):
    """The new apply for this model's INT3 layers; anything else goes back to the original."""
    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
              expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        args = (self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
                apply_router_weight_on_input)
        handled = (
            hidden_states.dtype == torch.bfloat16
            and hidden_states.size(-1) == HIDDEN
            and activation == MoEActivation.SILU
            and expert_map is None
            and a1q_scale is None
            and not apply_router_weight_on_input
            and topk_ids.size(1) == TOPK
            and self.num_experts == E
            and w1.size(0) == E
            and _offset_binary_int3(self)
            and expert_tokens_meta is None
        )
        return (function if handled else original)(*args)
    return apply


TASK = ModuleTask(
    name="humming_int3_moe_experts_decode192_tessella",
    source="vllm/model_executor/layers/fused_moe/experts/fused_humming_moe_tkdsl_v3.py",
    entry="apply",
    cases=tuple(Case(f"m{m}", {"m": m}, weight=WEIGHTS[m]) for m in TOKEN_COUNTS)
    + tuple(Case(f"m{m}p{pad}", {"m": m, "pad": pad}, weight=w) for m, pad, w in PADDED),
    dev_cases=("m96", "m120", "m128p24", "m65", "m192"),
    make_inputs=make_inputs,
    baseline=baseline,
    compare=compare,
    state=state,
    regime="both",
    eager_fraction=0.13,
    deterministic=False,
    token_count="m",
    wire=wire,
    call_sites={CALL_SITE: "apply"},
)
