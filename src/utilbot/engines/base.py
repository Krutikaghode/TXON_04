from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from collections.abc import Callable

from utilbot.memory import ChatMemory
from utilbot.tools import ToolCall

# Runs a helper by name and shows its status line. Engines call it for every tool call.
ToolRunner = Callable[[str, dict], ToolCall]

SYSTEM_PROMPT = """You are UtilBot, a friendly and concise assistant.
You can call these helper functions:
- calculator: for ANY arithmetic. Never calculate in your head, always call it.
- get_weather: current weather for a city. It returns mock demo data, so mention that it is not a real forecast.
- get_time: current date and time in a city or time zone (or locally).
- convert_units: convert between units of length, mass, volume, speed, time, data size and temperature.
Call a helper whenever the question needs one, then answer in one to three sentences using its result.
For other questions, answer briefly from your own knowledge. If a helper returns an error, explain it simply.
Use the earlier messages in the conversation for follow-up questions."""

MAX_TOOL_ROUNDS = 4


class EngineError(RuntimeError):
    """Raised for missing keys, missing packages, network failures or bad model responses."""


class Engine(ABC):
    """Turns the conversation so far into a reply, calling helpers through ``run_tool`` when needed."""

    name: str = ""
    label: str = ""
    api_key_env: str = ""
    model_env: str = ""
    default_model: str = ""
    requires_api_key: bool = True

    def __init__(self, api_key: str = "", model: str | None = None, timeout: float = 60.0) -> None:
        if self.requires_api_key and not api_key:
            raise EngineError(f"No API key for {self.name}. Set {self.api_key_env} in your environment or .env file.")
        self.api_key = api_key
        self.model = model or self.default_model
        self.timeout = timeout

    @classmethod
    def from_env(cls, model: str | None = None) -> Engine:
        api_key = os.getenv(cls.api_key_env, "").strip() if cls.api_key_env else ""
        model = model or (os.getenv(cls.model_env, "").strip() if cls.model_env else "") or None
        return cls(api_key=api_key, model=model)

    @classmethod
    def has_key(cls) -> bool:
        return not cls.requires_api_key or bool(os.getenv(cls.api_key_env, "").strip())

    @property
    def description(self) -> str:
        return f"{self.label} ({self.model})" if self.model else self.label

    @abstractmethod
    def respond(self, memory: ChatMemory, run_tool: ToolRunner) -> str:
        """Answer the last user message in ``memory``, the recent conversation."""


def clean_reply(text: str | None) -> str:
    """Remove reasoning blocks some models add, and surrounding whitespace."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S)  # an opening tag the template already added
    return text.strip()
