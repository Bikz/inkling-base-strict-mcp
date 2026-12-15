"""Shared renderer helpers and response text normalization for v2 evals and training."""

from __future__ import annotations

import json
from typing import Any

from tinker_cookbook.renderers import (
    Message,
    Renderer,
    TrainOnWhat,
    get_renderer,
    get_text_content,
    is_renderer_registered,
    register_renderer,
)
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer

TML_V0_EFFORT0_NAME = "tml_v0_effort0"


class TmlV0EffortZeroRenderer(TmlV0Renderer):
    """TmlV0 renderer locked to ``effort=0.0`` for both SFT/RL training and generation."""

    renderer_name = TML_V0_EFFORT0_NAME

    def build_generation_prompt(  # type: ignore[override]
        self,
        messages: list[Message] | Any,
        role: Any = "assistant",
        prefill: str | None = None,
        effort: float = 0.0,
    ) -> Any:
        return super().build_generation_prompt(messages, role=role, prefill=prefill, effort=effort)

    def build_supervised_examples(  # type: ignore[override]
        self,
        messages: list[Message] | Any,
        train_on_what: TrainOnWhat = TrainOnWhat.ALL_ASSISTANT_MESSAGES,
        effort: float = 0.0,
    ) -> list[Any]:
        return super().build_supervised_examples(
            messages, train_on_what=train_on_what, effort=effort
        )

    def build_supervised_example(  # type: ignore[override]
        self,
        messages: list[Message] | Any,
        train_on_what: TrainOnWhat = TrainOnWhat.ALL_ASSISTANT_MESSAGES,
        effort: float = 0.0,
    ) -> Any:
        return super().build_supervised_example(
            messages, train_on_what=train_on_what, effort=effort
        )


def ensure_v2_renderers_registered() -> None:
    """Register custom v2 renderers idempotently for Tinker SFT/RL workers."""
    if not is_renderer_registered(TML_V0_EFFORT0_NAME):
        register_renderer(
            TML_V0_EFFORT0_NAME,
            lambda tokenizer, _image_processor=None: TmlV0EffortZeroRenderer(tokenizer),
        )


def build_v2_renderer(renderer_name: str, tokenizer: Any) -> Renderer:
    """Resolve any built-in or v2 custom renderer."""
    ensure_v2_renderers_registered()
    return get_renderer(renderer_name, tokenizer)


def extract_response_text(message: Message) -> str:
    """Convert a parsed renderer Message into StrictMCP text for deterministic verification."""
    text = get_text_content(message).strip()
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return text

    rendered_calls: list[str] = []
    for call in tool_calls:
        fn = call.function
        try:
            args_obj = json.loads(fn.arguments)
            payload = json.dumps({"name": fn.name, "arguments": args_obj})
        except (TypeError, json.JSONDecodeError):
            payload = f'{{"name": {json.dumps(fn.name)}, "arguments": {fn.arguments}}}'
        rendered_calls.append(f"<tool_call>{payload}</tool_call>")

    calls_block = "\n".join(rendered_calls)
    return f"{text}\n{calls_block}".strip() if text else calls_block
