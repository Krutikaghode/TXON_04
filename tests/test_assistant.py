from __future__ import annotations

import pytest

from utilbot.assistant import Assistant, Status
from utilbot.engines import Engine, EngineError, RulesEngine


class Failing(Engine):
    name = "failing"
    label = "Failing"
    requires_api_key = False

    def respond(self, memory, run_tool):
        raise EngineError("402 Payment Required\nmore details")


class ToolUser(Engine):
    name = "tooluser"
    label = "Tool user"
    requires_api_key = False

    def respond(self, memory, run_tool):
        call = run_tool("calculator", {"expression": "2 + 3"})
        return f"The answer is {call.result['result']}."


def test_status_lines_for_tool_calls():
    statuses: list[Status] = []
    reply = Assistant(ToolUser()).ask("what's 2+3?", on_status=statuses.append)
    assert reply.text == "The answer is 5."
    assert [s.kind for s in statuses] == ["tool_start", "tool_done"]
    assert statuses[0].text == "Calling calculator(expression='2 + 3')"
    assert statuses[1].text.startswith("calculator returned: 2 + 3 = 5")
    assert reply.tool_calls[0].name == "calculator"


def test_tool_error_status():
    statuses: list[Status] = []
    Assistant(RulesEngine()).ask("1/0", on_status=statuses.append)
    assert statuses[-1].kind == "tool_error"
    assert "Division by zero" in statuses[-1].text


def test_memory_keeps_messages_and_tool_calls():
    assistant = Assistant(RulesEngine(), max_turns=3)
    assistant.ask("weather in Paris")
    assistant.ask("and in Berlin?")
    assert assistant.memory.user_messages == ["weather in Paris", "and in Berlin?"]
    assert assistant.memory.last_tool_call() == {"name": "get_weather", "arguments": {"city": "Berlin"}}
    for i in range(5):
        assistant.ask(f"{i} + 1")
    assert len(assistant.memory.user_messages) == 3
    assistant.reset()
    assert len(assistant.memory) == 0


def test_fallback_to_rules_when_the_engine_fails():
    statuses: list[Status] = []
    reply = Assistant(Failing()).ask("what is 2 + 2?", on_status=statuses.append)
    assert reply.text == "what is 2 + 2 = 4" or reply.text.endswith("= 4")
    assert reply.engine == "rules"
    assert statuses[0].kind == "notice"
    assert "Failing failed (402 Payment Required)" in statuses[0].text
    assert reply.notices == [statuses[0].text]


def test_no_fallback_raises_and_forgets_the_question():
    assistant = Assistant(Failing(), fallback=False)
    with pytest.raises(EngineError):
        assistant.ask("hi")
    assert len(assistant.memory) == 0


def test_create_falls_back_without_key():
    assistant, notice = Assistant.create("huggingface")
    assert isinstance(assistant.engine, RulesEngine)
    assert "HF_TOKEN" in notice


def test_create_without_fallback_raises():
    with pytest.raises(EngineError, match="OPENAI_API_KEY"):
        Assistant.create("openai", fallback=False)


def test_create_with_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assistant, notice = Assistant.create("openai", max_turns=4)
    assert notice is None
    assert assistant.engine.name == "openai"
    assert assistant.memory.max_turns == 4
    assert assistant.fallback


def test_rules_engine_has_no_fallback():
    assert not Assistant(RulesEngine()).fallback
