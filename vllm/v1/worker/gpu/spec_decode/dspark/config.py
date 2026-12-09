# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, Any

from vllm.config.speculative import (
    _MINIMAX_M3_MODEL_TYPES,
    _QWEN3_OMNI_DSPARK_ARCHITECTURE,
    _get_minimax_m3_dspark_draft,
    _validate_qwen3_omni_dspark,
)
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import (
    check_draft_lm_head_quantization,
)

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, SpeculativeConfig
    from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig


def dspark_block_size(spec: "SpeculativeConfig") -> int | None:
    """The draft model's trained block width, if its config declares one."""
    hf_config = spec.draft_model_config.hf_config
    block_size = getattr(hf_config, "block_size", None)
    if block_size is None:
        block_size = getattr(hf_config, "dspark_block_size", None)
    return block_size


class DSparkSpeculatorConfig(DFlashSpeculatorConfig):
    base_method = "dspark"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator"
    )
    supported_options = frozenset(
        {
            "dspark_draft_topk",
            "draft_lm_head_quantization",
            "dspark_suffix_min_match",
            "dspark_suffix_confidence",
        }
    )
    uses_separate_workspace_lane = True
    # DSpark predicts acceptance with its own confidence head.
    adaptive_verification_uses_draft_logits = False
    supports_pcp = True

    @classmethod
    def matches(cls, spec: "SpeculativeConfig") -> bool:
        # e.g. deepseek-ai/dspark_qwen3_8b_block7
        return "dspark" in spec.draft_model_config.model.lower()

    @classmethod
    def specialize(cls, spec: "SpeculativeConfig") -> type["SpeculatorConfig"]:
        if spec.dspark_suffix_min_match is None or issubclass(
            cls, DSparkSuffixSpeculatorConfig
        ):
            return cls
        if cls is not DSparkSpeculatorConfig:
            # The suffix config extends DSpark's own, not this subclass.
            raise ValueError(
                f"dspark_suffix_min_match is not supported by {cls.__name__}."
            )
        return DSparkSuffixSpeculatorConfig

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        target = spec.target_model_config
        if target is None:
            raise ValueError("target_model_config must be present for dspark")
        if target.hf_config.model_type in _MINIMAX_M3_MODEL_TYPES:
            load_config = spec.draft_load_config
            return _get_minimax_m3_dspark_draft(
                target, load_config.download_dir if load_config else None
            )
        # DeepSeek DSpark can ship the weights inside the target checkpoint.
        # Mistral Large 4 DSpark drafts ship in BF16.
        if (
            not spec.quantization
            and target.hf_text_config.model_type != "mistral_large_4"
        ):
            spec.quantization = target.quantization
        return target.model

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        draft = spec.draft_model_config
        target = spec.target_model_config
        if draft.speculator_config_class is None:
            # Not a self-contained DSpark draft: DeepSeek-V4(.1) DSpark reuses
            # the target's config, and its weights ship in the target checkpoint.
            is_v41 = target.hf_config.model_type == "deepseek_v41"
            draft.hf_config.model_type = "deepseek_v41" if is_v41 else "deepseek_v4"
            draft.hf_config.architectures = [
                "DSparkV41DraftModel" if is_v41 else "DSparkDraftModel"
            ]
            draft.quantization = target.quantization
            spec.update_arch_()
        elif (
            "MistralLarge4DSparkModel" in draft.architectures
            and spec.kv_cache_dtype is None
        ):
            # The target's sparse fp8_ds_mla cache layout does not apply to the
            # dense MLA draft layers.
            spec.kv_cache_dtype = "auto"

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        if spec.num_speculative_tokens is None:
            # DSpark's parallel width is independent of MTP stages.
            spec.num_speculative_tokens = dspark_block_size(spec)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        if (
            spec.dspark_suffix_confidence is not None
            and spec.dspark_suffix_min_match is None
        ):
            raise ValueError("dspark_suffix_confidence needs dspark_suffix_min_match.")
        draft = spec.draft_model_config
        hf_config = draft.hf_config
        dspark_draft_topk = spec.dspark_draft_topk
        if dspark_draft_topk is None:
            dspark_draft_topk = getattr(hf_config, "dspark_draft_topk", None)
        if dspark_draft_topk is not None:
            draft_vocab_size = (
                getattr(hf_config, "draft_vocab_size", None) or hf_config.vocab_size
            )
            if not 1 <= dspark_draft_topk <= draft_vocab_size:
                raise ValueError(
                    "dspark_draft_topk must be between 1 and the "
                    f"draft vocabulary size ({draft_vocab_size})"
                )
            if (
                "Qwen3DSparkModel" not in draft.architectures
                and _QWEN3_OMNI_DSPARK_ARCHITECTURE not in draft.architectures
            ):
                raise ValueError(
                    "dspark_draft_topk is only supported by "
                    "Qwen3DSparkModel and Qwen3OmniDSparkModel"
                )
            hf_config.dspark_draft_topk = dspark_draft_topk

        if spec.draft_lm_head_quantization is not None:
            # Other drafters may read lm_head.weight directly (e.g. Muse Spark).
            if not {"DSparkDraftModel", "DSparkV41DraftModel"} & set(
                draft.architectures
            ):
                raise ValueError(
                    "draft_lm_head_quantization is only supported by the "
                    "DeepSeek-V4/V4.1 DSpark drafters"
                )
            check_draft_lm_head_quantization(spec)

        assert spec.target_model_config is not None
        _validate_qwen3_omni_dspark(
            spec.target_model_config, draft, spec.num_speculative_tokens
        )

    @property
    def num_lookahead_tokens(self) -> int:
        hf_config = self.spec_config.draft_model_config.hf_config
        if getattr(hf_config, "sample_from_anchor", True):
            # Anchor-sampling DSpark drafts a block of num_speculative_tokens
            # query tokens in which the anchor itself is the first prediction
            # position (no separate bonus query).
            return self.num_speculative_tokens
        return super().num_lookahead_tokens

    def hash_factors(self) -> list[Any]:
        # Adaptive verification changes the DSpark draft graph.
        return [self.spec_config.enable_adaptive_verification]

    def pcp_unsupported_reason(self, parallel_config: "ParallelConfig") -> str | None:
        dcp_size = parallel_config.decode_context_parallel_size
        pcp_size = parallel_config.prefill_context_parallel_size
        if (
            dcp_size not in (1, pcp_size)
            and self.spec_config.draft_decode_context_parallel_size != 1
        ):
            return (
                "MRV2 PCP DSpark requires DCP=1 or DCP=PCP; got "
                f"DCP={dcp_size}, PCP={pcp_size}."
            )
        return super().pcp_unsupported_reason(parallel_config)


class DSparkSuffixSpeculatorConfig(DSparkSpeculatorConfig):
    """DSpark whose drafts a request's own token history can extend past the
    draft model's block (`dspark_suffix_min_match`)."""

    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dspark.suffix_extension.DSparkSuffixSpeculator"
    )
    # Every draft step scans each request's whole token history.
    prefer_dense_token_history = True

    @property
    def num_lookahead_tokens(self) -> int:
        # The draft model writes KV for its block only; the slots copied after
        # it are verified by the target, which the scheduler already reserves.
        block_size = dspark_block_size(self.spec_config)
        assert block_size is not None
        hf_config = self.spec_config.draft_model_config.hf_config
        if getattr(hf_config, "sample_from_anchor", True):
            return block_size
        return block_size + 1

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        block_size = dspark_block_size(spec)
        if block_size is None or spec.num_speculative_tokens <= block_size:
            raise ValueError(
                "dspark_suffix_min_match needs num_speculative_tokens above the "
                f"DSpark block size ({block_size}); got "
                f"{spec.num_speculative_tokens}."
            )
        if not spec.enable_adaptive_verification:
            # Without it every request verifies all num_speculative_tokens.
            raise ValueError(
                "dspark_suffix_min_match requires enable_adaptive_verification."
            )
        if spec.num_speculative_tokens_per_batch_size is not None:
            raise ValueError(
                "dspark_suffix_min_match does not support "
                "num_speculative_tokens_per_batch_size."
            )
        if spec.dspark_draft_topk is not None:
            raise ValueError(
                "dspark_suffix_min_match does not support dspark_draft_topk."
            )
