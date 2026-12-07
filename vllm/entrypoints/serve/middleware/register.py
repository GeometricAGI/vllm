# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
import inspect
from argparse import Namespace

from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware

from vllm import envs
from vllm.logger import init_logger
from vllm.tasks import SupportedTask

from .log_response import log_response

logger = init_logger(__name__)


def api_keys(args: Namespace) -> list[str]:
    """The keys the server accepts: --api-key, or VLLM_API_KEY without it,
    and the keys of VLLM_EXTRA_API_KEYS with either, each once.

    Extra keys are for the time a key is being changed, so a server that
    accepts any logs a warning with how many keys it accepts: one left behind
    is an old key that still opens the server. No key's value is logged.
    """
    main = [key for key in (args.api_key or [envs.VLLM_API_KEY]) if key]
    keys = list(dict.fromkeys([*main, *envs.VLLM_EXTRA_API_KEYS]))
    if extra := len(keys) - len(set(main)):
        logger.warning(
            "The API server accepts %d API keys, %d of them only from "
            "VLLM_EXTRA_API_KEYS. Remove the keys that are no longer in use.",
            len(keys),
            extra,
        )
    return keys


def init_entrypoints_middleware(
    args: Namespace,
    app: FastAPI,
    supported_tasks: tuple["SupportedTask", ...],
):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=args.allowed_origins,
        allow_credentials=args.allow_credentials,
        allow_methods=args.allowed_methods,
        allow_headers=args.allowed_headers,
    )

    if tokens := api_keys(args):
        from .authenticate import AuthenticationMiddleware

        app.add_middleware(AuthenticationMiddleware, tokens=tokens)

    if args.enable_request_id_headers:
        from .x_request_id import XRequestIdMiddleware

        app.add_middleware(XRequestIdMiddleware)

    if "generate" in supported_tasks:
        # Add scaling middleware to check for scaling state
        from vllm.entrypoints.serve.elastic_ep.middleware import ScalingMiddleware

        app.add_middleware(ScalingMiddleware)

    if "realtime" in supported_tasks:
        # Add WebSocket metrics middleware
        from vllm.entrypoints.speech_to_text.realtime.metrics import (
            WebSocketMetricsMiddleware,
        )

        app.add_middleware(WebSocketMetricsMiddleware)

    if envs.VLLM_DEBUG_LOG_API_SERVER_RESPONSE:
        logger.warning(
            "CAUTION: Enabling log response in the API Server. "
            "This can include sensitive information and should be "
            "avoided in production."
        )
        app.middleware("http")(log_response)

    for middleware in args.middleware:
        module_path, object_name = middleware.rsplit(".", 1)
        imported = getattr(importlib.import_module(module_path), object_name)
        if inspect.isclass(imported):
            app.add_middleware(imported)  # type: ignore[arg-type]
        elif inspect.iscoroutinefunction(imported):
            app.middleware("http")(imported)
        else:
            raise ValueError(
                f"Invalid middleware {middleware}. Must be a function or a class."
            )
