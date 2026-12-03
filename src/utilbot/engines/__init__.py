"""Engines that produce the replies: rule-based, Hugging Face, OpenAI or a local model."""

from __future__ import annotations

from utilbot.engines.base import SYSTEM_PROMPT, Engine, EngineError, ToolRunner
from utilbot.engines.local import LocalEngine
from utilbot.engines.openai_compat import HuggingFaceEngine, OpenAIEngine
from utilbot.engines.rules_engine import RulesEngine

ENGINES: dict[str, type[Engine]] = {
    HuggingFaceEngine.name: HuggingFaceEngine,
    OpenAIEngine.name: OpenAIEngine,
    LocalEngine.name: LocalEngine,
    RulesEngine.name: RulesEngine,
}

DEFAULT_ENGINE = HuggingFaceEngine.name


def get_engine(name: str, model: str | None = None) -> Engine:
    """Create an engine by name, reading its API key from the environment."""
    try:
        engine_cls = ENGINES[name]
    except KeyError:
        choices = ", ".join(ENGINES)
        raise EngineError(f"Unknown provider '{name}'. Choose one of: {choices}.") from None
    return engine_cls.from_env(model=model)


__all__ = [
    "DEFAULT_ENGINE",
    "ENGINES",
    "SYSTEM_PROMPT",
    "Engine",
    "EngineError",
    "HuggingFaceEngine",
    "LocalEngine",
    "OpenAIEngine",
    "RulesEngine",
    "ToolRunner",
    "get_engine",
]
