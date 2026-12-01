# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.chat_utils.item_tracker import _get_embeds_data
from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer
from vllm.tokenizers.deepseek_v41_encoding import (
    ASSISTANT_SP_TOKEN,
    LATEST_REMINDER_SP_TOKEN,
    SYSTEM_SP_TOKEN,
    USER_SP_TOKEN,
    eos_token,
    thinking_end_token,
    thinking_start_token,
)
from vllm.tokenizers.prefix_token_cache import PrefixTokenCache, unsafe_reason
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams, TokenizeParams

logger = init_logger(__name__)

_FIM_BEGIN = "<｜fim▁begin｜>"
_FIM_HOLE = "<｜fim▁hole｜>"
_FIM_END = "<｜fim▁end｜>"


class DeepseekV4Renderer(BaseRenderer[DeepseekV4Tokenizer]):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: DeepseekV4Tokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _apply_chat_template(self, *args, **kwargs):
        return self.get_tokenizer().apply_chat_template(*args, **kwargs), None

    def _build_prompt(self, rendered, mm_data, mm_uuids) -> DictPrompt:
        prompt_raw, image_order = rendered
        prompt = parse_dec_only_prompt(prompt_raw)
        image_uuids = (mm_uuids or {}).get("image", [])
        if image_order is not None and (
            not image_order or image_order != list(range(len(image_uuids)))
        ):
            for items in (mm_data, mm_uuids):
                if items is not None and "image" in items:
                    if image_order:
                        images = items["image"]
                        if isinstance(images, dict):
                            processor = self.get_mm_processor()
                            parsed = processor.info.parse_mm_data({"image": images})
                            items["image"] = _get_embeds_data(
                                "image",
                                [dict(parsed["image"][i]) for i in image_order],
                                processor,
                            )
                        else:
                            items["image"] = [images[i] for i in image_order]
                    else:
                        del items["image"]
        if mm_data:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids:
            prompt["multi_modal_uuids"] = mm_uuids
        return prompt

    def render_completion_suffix(self, prompt: str, suffix: str) -> str | None:
        return f"{_FIM_BEGIN}{prompt}{_FIM_HOLE}{suffix}{_FIM_END}"

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        rendered = self._apply_chat_template(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        return conversation, self._build_prompt(rendered, mm_data, mm_uuids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        rendered = await self._apply_chat_template_async(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        return conversation, self._build_prompt(rendered, mm_data, mm_uuids)


# Every turn's text starts after one of these and the generation prompt ends
# with one, so a turn's prompt reuses the previous prompt's ids up to its end.
_V41_BOUNDARY_TOKENS = (
    SYSTEM_SP_TOKEN,
    USER_SP_TOKEN,
    ASSISTANT_SP_TOKEN,
    LATEST_REMINDER_SP_TOKEN,
    thinking_start_token,
    thinking_end_token,
    eos_token,
)


class DeepseekV41Renderer(DeepseekV4Renderer):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: DeepseekV4Tokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._prefix_token_cache: PrefixTokenCache | None = None
        budget_mb = envs.VLLM_PREFIX_TOKEN_CACHE_MB
        if budget_mb > 0 and tokenizer is not None:
            backend = tokenizer.backend_tokenizer
            reason = unsafe_reason(backend, _V41_BOUNDARY_TOKENS)
            if reason is not None:
                logger.warning("Prefix token cache disabled: %s", reason)
            else:
                self._prefix_token_cache = PrefixTokenCache(
                    backend, _V41_BOUNDARY_TOKENS, budget_mb * 2**20
                )

    def _tokenize_prompt(
        self,
        prompt: TextPrompt,
        params: TokenizeParams,
    ) -> TokensPrompt:
        cache = self._prefix_token_cache
        kwargs = params.get_encode_kwargs()
        if (
            cache is None
            or kwargs.get("add_special_tokens")
            or self._wants_offsets(prompt, params)
        ):
            return super()._tokenize_prompt(prompt, params)

        tokenizer = self.get_tokenizer()
        token_ids = cache.encode(
            prompt["prompt"],
            lambda text: tokenizer(text, **kwargs)["input_ids"],
            salt=prompt.get("cache_salt"),
            max_length=kwargs.get("max_length") if kwargs.get("truncation") else None,
        )
        if token_ids is None:
            return super()._tokenize_prompt(prompt, params)
        return self._build_tokens_prompt(token_ids, prompt)

    def _apply_chat_template(self, *args, **kwargs):
        image_order: list[int] = []
        kwargs["image_order"] = image_order
        prompt_raw = self.get_tokenizer().apply_chat_template(*args, **kwargs)
        return prompt_raw, image_order
