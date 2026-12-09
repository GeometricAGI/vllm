# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import pytest

from tests.evals.gsm8k.gsm8k_eval import evaluate_gsm8k_offline
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Vector
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSuffixSpeculatorConfig

from ...utils import (
    compute_acceptance_len,
    compute_acceptance_rate,
    get_spec_decode_metric_value,
)

REGRESSION_TOLERANCE = 0.95
# Accepted drafts past DSpark's block per draft step on the copy prompts, on
# B300: 2.522 in two runs with the suffix extension; 0.314 and 0.343 for plain
# DSpark at the same width.
PAST_BLOCK_THRESHOLD = 1.4


@dataclass(frozen=True)
class DSparkCorrectnessConfig:
    model: str
    draft_model: str
    reference_accuracy: float
    reference_acceptance_rate: float
    reference_acceptance_len: float
    num_speculative_tokens: int = 7
    max_model_len: int = 4096
    max_num_seqs: int | None = None
    num_questions: int = 1319
    max_tokens: int = 256
    use_chat_completions: bool = False
    chat_template_kwargs: dict[str, object] | None = None
    attention_backend: str | None = None
    gpu_memory_utilization: float | None = None
    enforce_eager: bool = False
    disable_flashinfer_sampler: bool = False
    language_model_only: bool = False


# References from 12 full GSM8K runs at temperature 1.0: accuracy 0.782-0.814,
# acceptance rate 0.418-0.434, acceptance length 3.928-4.037.
QWEN3_DSPARK_DEEPSPEC = DSparkCorrectnessConfig(
    model="Qwen/Qwen3-4B-FP8",
    draft_model="deepseek-ai/dspark_qwen3_4b_block7",
    reference_accuracy=0.801,
    reference_acceptance_rate=0.428,
    reference_acceptance_len=3.994,
    attention_backend="FLASH_ATTN",
)

# References from five 200-question runs at temperature 1.0: accuracy
# 0.900-0.955, acceptance rate 0.578-0.595, acceptance length 5.044-5.167.
GEMMA4_DSPARK_DEEPSPEC = DSparkCorrectnessConfig(
    model="RedHatAI/gemma-4-12B-it-NVFP4",
    draft_model="deepseek-ai/dspark_gemma4_12b_block7",
    reference_accuracy=0.92,
    reference_acceptance_rate=0.58,
    reference_acceptance_len=5.0,
    max_num_seqs=32,
    num_questions=200,
    use_chat_completions=True,
    enforce_eager=True,
    disable_flashinfer_sampler=True,
    language_model_only=True,
)

# Reference from 200 GSM8K questions at temperature 1.0.
QWEN3_6_DSPARK_SPECULATORS = DSparkCorrectnessConfig(
    model="RedHatAI/Qwen3.6-35B-A3B-NVFP4",
    draft_model="RedHatAI/Qwen3.6-35B-A3B-speculator.dspark",
    reference_accuracy=0.85,
    reference_acceptance_rate=0.41,
    reference_acceptance_len=4.25,
    num_speculative_tokens=8,
    max_num_seqs=32,
    num_questions=200,
    use_chat_completions=True,
    chat_template_kwargs={"enable_thinking": False},
    language_model_only=True,
)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(QWEN3_DSPARK_DEEPSPEC, id="qwen3-deepspec"),
        pytest.param(GEMMA4_DSPARK_DEEPSPEC, id="gemma4-deepspec"),
        pytest.param(QWEN3_6_DSPARK_SPECULATORS, id="qwen3.6-speculators"),
    ],
)
def test_dspark_correctness_and_acceptance_rate(
    monkeypatch: pytest.MonkeyPatch,
    config: DSparkCorrectnessConfig,
    vllm_runner,
):
    """Guard GSM8K accuracy and acceptance metrics for DSpark models."""
    if config.disable_flashinfer_sampler:
        monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")

    speculative_config = {
        "method": "dspark",
        "model": config.draft_model,
        "num_speculative_tokens": config.num_speculative_tokens,
        "draft_sample_method": "probabilistic",
    }
    if config.attention_backend is not None and current_platform.is_cuda():
        speculative_config["attention_backend"] = config.attention_backend

    runner_config = {
        "block_size": None,
        "trust_remote_code": True,
        "speculative_config": speculative_config,
        "max_model_len": config.max_model_len,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "enforce_eager": config.enforce_eager,
        "enable_chunked_prefill": None,
        "enable_prefix_caching": False,
        "disable_log_stats": False,
        "compilation_config": CompilationConfig(),
    }
    if config.max_num_seqs is not None:
        runner_config["max_num_seqs"] = config.max_num_seqs
    if config.language_model_only:
        runner_config["language_model_only"] = True

    with vllm_runner(config.model, **runner_config) as spec_runner:
        spec_llm = spec_runner.llm
        results = evaluate_gsm8k_offline(
            spec_llm,
            num_questions=config.num_questions,
            max_tokens=config.max_tokens,
            temperature=1.0,
            use_chat_completions=config.use_chat_completions,
            chat_template_kwargs=config.chat_template_kwargs,
        )
        accuracy = results["accuracy"]
        metrics = spec_llm.get_metrics()
        acceptance_rate = compute_acceptance_rate(metrics)
        acceptance_len = compute_acceptance_len(metrics)
        context = f"DSpark target={config.model}, draft={config.draft_model}"
        metrics_summary = (
            f"gsm8k_accuracy={accuracy:.3f}, "
            f"acceptance_rate={acceptance_rate:.3f}, "
            f"acceptance_len={acceptance_len:.3f}"
        )
        print(f"{context}: {metrics_summary}")

        assert accuracy >= config.reference_accuracy * REGRESSION_TOLERANCE, (
            f"{context}: {metrics_summary}"
        )
        assert (
            acceptance_rate >= config.reference_acceptance_rate * REGRESSION_TOLERANCE
        ), f"{context}: {metrics_summary}"
        assert (
            acceptance_len >= config.reference_acceptance_len * REGRESSION_TOLERANCE
        ), f"{context}: {metrics_summary}"


# Text the model is asked to repeat: its answer copies a span of its own prompt.
_COPY_TEXT = (
    "The committee met on Tuesday to review the quarterly budget, the hiring "
    "plan for the platform team, and the schedule for migrating the billing "
    "service to the new cluster. After a long discussion, it approved the "
    "budget with two amendments, postponed the hiring plan until the next "
    "meeting, and asked the infrastructure group to publish a detailed "
    "migration checklist, including rollback steps, by the end of the month."
)


def test_dspark_suffix_extension(vllm_runner):
    """With `dspark_suffix_min_match`, requests that repeat their own text get
    drafts accepted past DSpark's block, and GSM8K accuracy holds."""
    config = QWEN3_DSPARK_DEEPSPEC
    block_size = 7  # The draft checkpoint's DSpark block.
    with vllm_runner(
        config.model,
        block_size=None,
        trust_remote_code=True,
        speculative_config={
            "method": "dspark",
            "model": config.draft_model,
            "num_speculative_tokens": 16,
            "draft_sample_method": "probabilistic",
            "enable_adaptive_verification": True,
            "dspark_suffix_min_match": 8,
            **(
                {"attention_backend": config.attention_backend}
                if config.attention_backend and current_platform.is_cuda()
                else {}
            ),
        },
        max_model_len=config.max_model_len,
        enable_prefix_caching=False,
        disable_log_stats=False,
        compilation_config=CompilationConfig(),
    ) as runner:
        llm = runner.llm
        # A draft model declaring its config must not bypass the suffix path.
        spec_config = llm.llm_engine.vllm_config.speculative_config
        assert isinstance(spec_config.speculator_config, DSparkSuffixSpeculatorConfig)
        results = evaluate_gsm8k_offline(
            llm, num_questions=400, max_tokens=config.max_tokens, temperature=1.0
        )
        prompt = (
            "Repeat the following paragraph exactly, three times, separated by "
            f"blank lines.\n\n{_COPY_TEXT}"
        )
        before = llm.get_metrics()
        llm.chat(
            [[{"role": "user", "content": prompt}]] * 8,
            SamplingParams(temperature=1.0, max_tokens=512),
            chat_template_kwargs={"enable_thinking": False},
        )
        after = llm.get_metrics()

    accuracy = results["accuracy"]
    assert accuracy >= config.reference_accuracy * REGRESSION_TOLERANCE, accuracy

    def per_pos(metrics) -> list[int]:
        return next(
            m.values
            for m in metrics
            if isinstance(m, Vector)
            and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
        )

    name = "vllm:spec_decode_num_drafts"
    num_drafts = get_spec_decode_metric_value(
        after, name
    ) - get_spec_decode_metric_value(before, name)
    accepted = [a - b for a, b in zip(per_pos(after), per_pos(before))]
    past_block = sum(accepted[block_size:]) / num_drafts
    print(f"gsm8k_accuracy={accuracy:.3f}, accepted past the block={past_block:.3f}")
    assert past_block > PAST_BLOCK_THRESHOLD, past_block
