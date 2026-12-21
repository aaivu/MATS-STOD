"""Optional OpenAI-compatible provider.

Kept so that model choice, which is still an open research decision, can be
compared against a non-Google model without touching the pipeline. Not used by
the default config.
"""

from __future__ import annotations

import os
import time
from typing import Any

from ..config import LLMSettings
from .base import LLMClient, LLMError, LLMResponse, Message
from .probes import translation_probe_prompt


class OpenAICompatClient(LLMClient):
    """Any endpoint that speaks the OpenAI chat-completions API."""

    provider = "openai_compat"

    def __init__(self, settings: LLMSettings) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "openai is not installed. Install the optional dependency:\n"
                "  uv sync --extra openai"
            ) from exc
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        if not api_key:
            raise LLMError("OPENAI_API_KEY (or LLM_API_KEY) is not set.")
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=settings.timeout_s, max_retries=0,
        )
        self.settings = settings
        self.model = settings.model
        self.cache_namespace = (
            f"{self.provider}/thinking-off" if settings.openai_disable_thinking else self.provider
        )

    def complete(
        self,
        messages: list[Message],
        schema: dict[str, Any] | None = None,
        **params: Any,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [m.as_dict() for m in messages],
            "temperature": params.get("temperature", self.settings.temperature),
            "max_tokens": params.get("max_output_tokens", self.settings.max_output_tokens),
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        if self.settings.openai_disable_thinking:
            kwargs["reasoning_effort"] = "none"
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if params.get("stop"):
            kwargs["stop"] = list(params["stop"])
        # Mirrors Gemini's thinking_budget convention (None = model default,
        # 0 = no reasoning). Some servers (observed: llama.cpp serving a
        # reasoning-tuned Gemma build) return chain-of-thought in a separate
        # reasoning_content field and spend the entire max_tokens budget on
        # it, leaving `content` empty and finish_reason="length" even on a
        # short document. These extra_body keys are the two conventions
        # observed to suppress that; a server that does not recognise them
        # ignores the unknown fields.
        budget = params.get("thinking_budget", self.settings.thinking_budget)
        if budget == 0:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
            }

        return self._request(kwargs)

    def check_translation(
        self, *, text: str, source: str, target: str, source_name: str, target_name: str,
    ) -> LLMResponse:
        """Test TranslateGemma without passing through the server's chat template."""
        return self._request({
            "model": self.model,
            "prompt": translation_probe_prompt(text, source, target, source_name, target_name),
            "temperature": 0.0,
            "max_tokens": 128,
            "stop": ["<end_of_turn>", "<eos>"],
            # The rendered prompt already includes BOS and turn delimiters.
            "extra_body": {"add_special_tokens": False},
        }, raw_completion=True)

    def _request(
        self, kwargs: dict[str, Any], *, raw_completion: bool = False,
    ) -> LLMResponse:
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries):
            try:
                started = time.perf_counter()
                endpoint = (
                    self._client.completions if raw_completion else self._client.chat.completions
                )
                resp = endpoint.create(**kwargs)
                latency = time.perf_counter() - started
                usage = resp.usage
                content = (
                    resp.choices[0].text if raw_completion else resp.choices[0].message.content
                )
                return LLMResponse(
                    text=(content or "").strip(),
                    tokens_in=int(getattr(usage, "prompt_tokens", 0) or 0),
                    tokens_out=int(getattr(usage, "completion_tokens", 0) or 0),
                    model=self.model,
                    latency_s=latency,
                    raw={"finish_reason": resp.choices[0].finish_reason},
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == self.settings.max_retries - 1:
                    break
                time.sleep(2**attempt)
        raise LLMError(f"OpenAI-compatible call failed: {last_error}")
