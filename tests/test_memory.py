from __future__ import annotations

import pytest

from utilbot.memory import ChatMemory


def test_keeps_only_recent_turns():
    memory = ChatMemory(max_turns=2)
    for i in range(5):
        memory.add_user(f"question {i}")
        memory.add_assistant(f"answer {i}")
    assert len(memory) == 4
    assert memory.user_messages == ["question 3", "question 4"]
    assert memory.as_chat()[0] == {"role": "user", "content": "question 3"}


def test_last_tool_call():
    memory = ChatMemory()
    assert memory.last_tool_call() is None
    memory.add_user("weather in Paris")
    memory.add_assistant("...", [{"name": "get_weather", "arguments": {"city": "Paris"}}])
    memory.add_user("thanks")
    memory.add_assistant("You're welcome!")
    assert memory.last_tool_call() == {"name": "get_weather", "arguments": {"city": "Paris"}}


def test_clear():
    memory = ChatMemory()
    memory.add_user("hi")
    memory.clear()
    assert memory.user_messages == []


def test_invalid_size():
    with pytest.raises(ValueError):
        ChatMemory(max_turns=0)
