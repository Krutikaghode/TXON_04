"""The assistant: chat memory, an engine, status updates for helper calls, and the rule-based fallback."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from utilbot.engines import DEFAULT_ENGINE, Engine, EngineError, RulesEngine, get_engine
from utilbot.memory import DEFAULT_MAX_TURNS, ChatMemory
from utilbot.tools import ToolCall, run_tool

log = logging.getLogger("utilbot")


@dataclass
class Status:
    """A status update for the user: a helper is being called, has finished, or a fallback happened."""

    kind: str  # "tool_start", "tool_done", "tool_error" or "notice"
    text: str
    call: ToolCall | None = None


StatusCallback = Callable[[Status], None]


@dataclass
class Reply:
    text: str
    engine: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)


def describe_start(name: str, arguments: dict) -> str:
    args = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
    return f"Calling {name}({args})"


def describe_done(call: ToolCall) -> str:
    if call.ok:
        return f"{call.name} returned: {call.summary} ({call.seconds * 1000:.0f} ms)"
    return f"{call.name} failed: {call.error}"


class Assistant:
    """Keeps the conversation and answers each message with the chosen engine.

    If the engine fails (no credit left, network down, model not available) and
    ``fallback`` is on, that message is answered by the rule-based engine instead, and a
    notice says so.
    """

    def __init__(self, engine: Engine, max_turns: int = DEFAULT_MAX_TURNS, fallback: bool = True) -> None:
        self.engine = engine
        self.memory = ChatMemory(max_turns=max_turns)
        self.fallback = fallback and not isinstance(engine, RulesEngine)
        self._rules = RulesEngine()

    @classmethod
    def create(
        cls,
        provider: str = DEFAULT_ENGINE,
        model: str | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        fallback: bool = True,
    ) -> tuple[Assistant, str | None]:
        """Build an assistant for a provider. Without its key, use the rule-based engine (if allowed).

        Returns the assistant and a notice to show the user when it fell back, else None.
        """
        try:
            engine = get_engine(provider, model)
        except EngineError as exc:
            if not fallback or provider not in {"huggingface", "openai"} or "No API key" not in str(exc):
                raise
            notice = f"{exc} Using the rule-based engine instead (math, weather, time, units)."
            return cls(RulesEngine(), max_turns=max_turns, fallback=False), notice
        return cls(engine, max_turns=max_turns, fallback=fallback), None

    def ask(self, text: str, on_status: StatusCallback | None = None) -> Reply:
        """Answer one message. ``on_status`` receives a Status for every helper call and fallback."""
        calls: list[ToolCall] = []
        notices: list[str] = []

        def emit(status: Status) -> None:
            if status.kind == "notice":
                notices.append(status.text)
            if on_status:
                on_status(status)

        def runner(name: str, arguments: dict) -> ToolCall:
            emit(Status("tool_start", describe_start(name, arguments)))
            call = run_tool(name, arguments)
            calls.append(call)
            log.debug("tool %s(%s) -> %s", name, arguments, call.result or call.error)
            emit(Status("tool_done" if call.ok else "tool_error", describe_done(call), call))
            return call

        self.memory.add_user(text)
        engine = self.engine
        try:
            answer = engine.respond(self.memory, runner)
        except EngineError as exc:
            if not self.fallback:
                self.memory.messages.pop()  # forget the question that got no answer
                raise
            first_line = str(exc).splitlines()[0]
            emit(Status("notice", f"{engine.label} failed ({first_line}). Answering with the rule-based engine."))
            log.debug("engine error", exc_info=True)
            engine = self._rules
            answer = engine.respond(self.memory, runner)

        self.memory.add_assistant(answer, [{"name": c.name, "arguments": c.arguments} for c in calls if c.ok])
        return Reply(text=answer, engine=engine.name, tool_calls=calls, notices=notices)

    def reset(self) -> None:
        self.memory.clear()
