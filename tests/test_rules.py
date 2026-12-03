from __future__ import annotations

import pytest

from utilbot.memory import ChatMemory
from utilbot.rules import looks_like_math, parse, to_expression


@pytest.mark.parametrize(
    ("message", "tool", "arguments"),
    [
        ("What is 12 * (3 + 4)?", "calculator", {"expression": "12 * (3 + 4)"}),
        ("calculate 2^8", "calculator", {"expression": "2^8"}),
        ("15% of 80", "calculator", {"expression": "15 / 100 * 80"}),
        ("what's the square root of 144", "calculator", {"expression": "sqrt(144)"}),
        ("7 plus 5 times 2", "calculator", {"expression": "7 + 5 * 2"}),
        ("5!", "calculator", {"expression": "factorial(5)"}),
        ("3 squared", "calculator", {"expression": "(3) ** 2"}),
        ("100 / 7", "calculator", {"expression": "100 / 7"}),
        ("Convert 5 km to miles", "convert_units", {"value": 5, "from_unit": "km", "to_unit": "miles"}),
        ("100 F to C", "convert_units", {"value": 100, "from_unit": "F", "to_unit": "C"}),
        ("what is 2.5 kg in pounds?", "convert_units", {"value": 2.5, "from_unit": "kg", "to_unit": "pounds"}),
        ("how many grams in a pound?", "convert_units", {"value": 1, "from_unit": "pound", "to_unit": "grams"}),
        ("What's the weather in Paris?", "get_weather", {"city": "Paris"}),
        ("is it raining in New York right now?", "get_weather", {"city": "New York"}),
        ("temperature in Tokyo in fahrenheit", "get_weather", {"city": "Tokyo", "units": "fahrenheit"}),
        ("What time is it in Tokyo?", "get_time", {"location": "Tokyo"}),
        ("what time is it", "get_time", {}),
        ("what's the date today?", "get_time", {}),
        ("time in Europe/Berlin", "get_time", {"location": "Europe/Berlin"}),
    ],
)
def test_tool_intents(message, tool, arguments):
    plan = parse(message)
    assert plan.tool == tool
    assert plan.arguments == arguments


@pytest.mark.parametrize(
    ("message", "intent", "text"),
    [
        ("hello", "greeting", "Hello!"),
        ("thanks a lot", "thanks", "welcome"),
        ("bye", "bye", "Goodbye"),
        ("tell me a joke", "joke", ""),
        ("who are you?", "faq", "UtilBot"),
        ("what can you do?", "faq", "Unit conversion"),
        ("what is AI", "faq", "Artificial intelligence"),
        ("weather", "weather", "Which city?"),
        ("what is the capital of France?", "unknown", "rule-based"),
        ("", "empty", "Say something"),
        ("what is 5 apples in a basket", "unknown", ""),
    ],
)
def test_direct_replies(message, intent, text):
    plan = parse(message)
    assert plan.tool is None
    assert plan.intent == intent
    assert text in plan.reply


def remember(*exchanges):
    memory = ChatMemory()
    for user, tool_calls in exchanges:
        memory.add_user(user)
        memory.add_assistant("ok", tool_calls)
    return memory


def test_follow_up_reuses_last_weather_city_change():
    memory = remember(("weather in Paris", [{"name": "get_weather", "arguments": {"city": "Paris"}}]))
    plan = parse("And in London?", memory)
    assert plan.tool == "get_weather"
    assert plan.arguments == {"city": "London"}


def test_follow_up_changes_units():
    memory = remember(("weather in Paris", [{"name": "get_weather", "arguments": {"city": "Paris"}}]))
    plan = parse("in fahrenheit?", memory)
    assert plan.arguments == {"city": "Paris", "units": "fahrenheit"}


def test_follow_up_time_and_units():
    memory = remember(("time in Tokyo", [{"name": "get_time", "arguments": {"location": "Tokyo"}}]))
    assert parse("what about Sydney?", memory).arguments == {"location": "Sydney"}
    args = {"value": 5, "from_unit": "km", "to_unit": "miles"}
    memory = remember(("5 km to miles", [{"name": "convert_units", "arguments": args}]))
    assert parse("and in meters?", memory).arguments == {**args, "to_unit": "meters"}


def test_weather_question_without_city_uses_the_last_city():
    memory = remember(("weather in Pune", [{"name": "get_weather", "arguments": {"city": "Pune"}}]))
    assert parse("is it windy?", memory).arguments == {"city": "Pune"}


def test_follow_up_without_history_is_not_a_tool():
    assert parse("and in London?").tool is None


def test_name_memory():
    memory = ChatMemory()
    memory.add_user("Hi, my name is Krutika")
    assert "Krutika" in parse("Hi, my name is Krutika", memory).reply
    memory.add_assistant("Nice to meet you")
    memory.add_user("what's my name?")
    assert parse("what's my name?", memory).reply == "Your name is Krutika."
    assert "Hello Krutika" in parse("hello", memory).reply


def test_name_unknown_and_not_names():
    assert "haven't told me" in parse("what's my name?").reply
    assert parse("I'm fine").intent != "name"


def test_history():
    memory = ChatMemory()
    for text in ("weather in Paris", "2 + 2", "what did I ask before?"):
        memory.add_user(text)
    reply = parse("what did I ask before?", memory).reply
    assert "1. weather in Paris" in reply
    assert "2. 2 + 2" in reply
    assert "what did I ask" not in reply.split("\n", 1)[1]


def test_history_when_empty():
    memory = ChatMemory()
    memory.add_user("what did I ask before?")
    assert "first thing" in parse("what did I ask before?", memory).reply


def test_math_helpers():
    assert to_expression("square root of 16 plus 2") == "sqrt(16) + 2"
    assert looks_like_math("2 + 2")
    assert looks_like_math("sqrt(2) * pi")
    assert not looks_like_math("the answer")
    assert not looks_like_math("5 apples")
