"""OpenAI and Hugging Face engines. Both speak the OpenAI chat completions API with tool calling.

Hugging Face Inference Providers expose an OpenAI-compatible endpoint at
https://router.huggingface.co/v1, so the same code serves both: only the base URL, the key
and the default model differ.
"""

from __future__ import annotations

import json
from typing import Any

from utilbot.engines.base import MAX_TOOL_ROUNDS, SYSTEM_PROMPT, Engine, EngineError, ToolRunner, clean_reply
from utilbot.memory import ChatMemory
from utilbot.tools import tool_schemas

HF_ROUTER_URL = "https://router.huggingface.co/v1"
HF_TOKENS_URL = "https://huggingface.co/settings/tokens"
HF_PROVIDER_SETTINGS_URL = "https://huggingface.co/settings/inference-providers"
HF_MODELS_URL = "https://huggingface.co/models?pipeline_tag=text-generation&inference_provider=all"


class OpenAIEngine(Engine):
    name = "openai"
    label = "OpenAI"
    api_key_env = "OPENAI_API_KEY"
    model_env = "OPENAI_MODEL"
    default_model = "gpt-4o-mini"
    base_url: str | None = None

    def __init__(self, api_key: str = "", model: str | None = None, timeout: float = 60.0, client: Any = None):
        super().__init__(api_key, model, timeout)
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout, max_retries=1)
        self._client = client

    def respond(self, memory: ChatMemory, run_tool: ToolRunner) -> str:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, *memory.as_chat()]
        tools = tool_schemas()

        for _ in range(MAX_TOOL_ROUNDS):
            message = self._complete(messages, tools)
            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                return self._final_text(message)

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": _arguments_text(tc.function.arguments)},
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                call = run_tool(tc.function.name, parse_arguments(tc.function.arguments))
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(call.to_message_content())}
                )

        # Too many rounds of tool calls: ask for an answer with what it has.
        return self._final_text(self._complete(messages, tools, tool_choice="none"))

    def _complete(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> Any:
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=0.2,
                max_tokens=600,
            )
        except Exception as exc:  # the SDK raises many error types; all of them end this request
            raise EngineError(f"{self.label} request failed: {exc}{self.hint_for(exc)}") from exc
        if not getattr(response, "choices", None):
            raise EngineError(f"{self.label} returned no answer (model: {self.model}).")
        return response.choices[0].message

    def _final_text(self, message: Any) -> str:
        text = clean_reply(getattr(message, "content", None))
        if not text:
            raise EngineError(f"{self.label} returned an empty answer (model: {self.model}).")
        return text

    def hint_for(self, exc: Exception) -> str:
        status = getattr(exc, "status_code", None)
        if status == 401:
            return f"\n\nHint: {self.api_key_env} is wrong or revoked. Create a new key."
        if status == 429:
            return "\n\nHint: rate limit or quota reached. Wait a moment, or check your plan and billing."
        return ""


class HuggingFaceEngine(OpenAIEngine):
    """Hugging Face Inference Providers (free monthly credit) through the OpenAI-compatible router.

    The model must support tool calling on at least one provider you have enabled. The name
    may carry a routing suffix such as ``:fastest``, ``:cheapest`` or a provider name.
    """

    name = "huggingface"
    label = "Hugging Face"
    api_key_env = "HF_TOKEN"
    model_env = "HF_MODEL"
    # Open-weight model with tool calling, served by several inference providers (Groq, Together, ...).
    default_model = "openai/gpt-oss-20b"
    base_url = HF_ROUTER_URL

    def hint_for(self, exc: Exception) -> str:
        message = str(exc).lower()
        status = getattr(exc, "status_code", None)
        if "model_not_supported" in message or "not supported by any provider" in message or status == 404:
            return (
                f"\n\nHint: none of the inference providers you have enabled serve '{self.model}'.\n"
                "  - Pick another model with -m or HF_MODEL, e.g. -m meta-llama/Llama-3.1-8B-Instruct\n"
                f"  - Models with a provider: {HF_MODELS_URL}\n"
                f"  - Or enable more providers at {HF_PROVIDER_SETTINGS_URL}"
            )
        if "tool" in message and ("not support" in message or "invalid" in message):
            return (
                f"\n\nHint: '{self.model}' or its provider does not support tool calling here. "
                "Try another model, or add a provider suffix such as :together or :nebius."
            )
        if status == 403 or "sufficient permissions" in message:
            return (
                "\n\nHint: your token cannot call Inference Providers. A 'Read' token is not enough.\n"
                f"  Create a fine-grained token at {HF_TOKENS_URL} with "
                "'Make calls to Inference Providers' ticked, and put it in HF_TOKEN."
            )
        if status == 401:
            return f"\n\nHint: HF_TOKEN is invalid or expired. Create a new one at {HF_TOKENS_URL}."
        if status == 402 or "exceeded your monthly included credits" in message:
            return (
                "\n\nHint: your free Inference Providers credit for this month is used up. "
                "Wait for it to reset, or use --provider local (free, on your computer) or --provider rules."
            )
        return super().hint_for(exc)


def parse_arguments(raw: Any) -> dict[str, Any]:
    """Tool arguments arrive as a JSON string (OpenAI) or already as a dict (some providers)."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {"_raw": str(raw)}
    return value if isinstance(value, dict) else {"_raw": value}


def _arguments_text(raw: Any) -> str:
    return raw if isinstance(raw, str) else json.dumps(raw or {})
