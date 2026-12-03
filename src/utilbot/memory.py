"""Short-term chat memory: the most recent messages, kept in a plain list."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_MAX_TURNS = 10


@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # [{"name": ..., "arguments": {...}}]

    def to_chat(self) -> dict[str, str]:
        """The message in the role/content format chat models expect."""
        return {"role": self.role, "content": self.content}


class ChatMemory:
    """Keeps the last ``max_turns`` exchanges (a user message and the reply to it).

    Older messages are dropped, so prompts stay small and the assistant only "remembers"
    the recent conversation. The helpers it called are kept with each reply, which lets the
    rule-based engine understand follow-ups such as "and in Paris?".
    """

    def __init__(self, max_turns: int = DEFAULT_MAX_TURNS) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.max_turns = max_turns
        self.messages: list[Message] = []

    def add_user(self, content: str) -> None:
        self.messages.append(Message("user", content))
        self._trim()

    def add_assistant(self, content: str, tool_calls: list[dict[str, Any]] | None = None) -> None:
        self.messages.append(Message("assistant", content, list(tool_calls or [])))
        self._trim()

    def _trim(self) -> None:
        limit = self.max_turns * 2
        if len(self.messages) > limit:
            del self.messages[: len(self.messages) - limit]

    def clear(self) -> None:
        self.messages.clear()

    @property
    def user_messages(self) -> list[str]:
        """The recent user messages, oldest first."""
        return [m.content for m in self.messages if m.role == "user"]

    def as_chat(self) -> list[dict[str, str]]:
        return [m.to_chat() for m in self.messages]

    def last_tool_call(self) -> dict[str, Any] | None:
        """The most recent helper call in the conversation, if any."""
        for message in reversed(self.messages):
            if message.tool_calls:
                return message.tool_calls[-1]
        return None

    def __len__(self) -> int:
        return len(self.messages)
