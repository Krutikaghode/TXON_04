from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from utilbot.engines import ENGINES, EngineError, HuggingFaceEngine, LocalEngine, OpenAIEngine, RulesEngine, get_engine
from utilbot.engines.base import MAX_TOOL_ROUNDS, clean_reply
from utilbot.engines.local import download_hint, parse_tool_calls
from utilbot.engines.openai_compat import HF_ROUTER_URL, parse_arguments
from utilbot.memory import ChatMemory
from utilbot.tools import run_tool


def tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def message(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeClient:
    """Stands in for openai.OpenAI: returns the queued responses and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def memory_with(text):
    memory = ChatMemory()
    memory.add_user(text)
    return memory


def recorder():
    calls = []

    def run(name, arguments):
        call = run_tool(name, arguments)
        calls.append(call)
        return call

    return run, calls


def test_openai_tool_loop():
    client = FakeClient(
        message(tool_calls=[tool_call("calculator", '{"expression": "6 * 7"}')]),
        message(content="6 times 7 is 42."),
    )
    engine = OpenAIEngine(api_key="sk-test", client=client)
    run, calls = recorder()

    assert engine.respond(memory_with("what is 6*7?"), run) == "6 times 7 is 42."
    assert [c.result["result"] for c in calls] == ["42"]

    first, second = client.requests
    assert first["model"] == "gpt-4o-mini"
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][-1] == {"role": "user", "content": "what is 6*7?"}
    assert {t["function"]["name"] for t in first["tools"]} == {"calculator", "get_weather", "get_time", "convert_units"}
    assert second["messages"][-2]["tool_calls"][0]["function"]["name"] == "calculator"
    tool_message = second["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["tool_call_id"] == "call_1"
    assert json.loads(tool_message["content"])["result"] == "42"


def test_openai_several_tools_and_dict_arguments():
    client = FakeClient(
        message(
            tool_calls=[
                tool_call("get_weather", {"city": "Paris"}, "a"),
                tool_call("get_time", '{"location": "Paris"}', "b"),
            ]
        ),
        message(content="<think>hmm</think>It is 13°C in Paris."),
    )
    run, calls = recorder()
    reply = OpenAIEngine(api_key="k", client=client).respond(memory_with("Paris weather and time?"), run)
    assert reply == "It is 13°C in Paris."
    assert [c.name for c in calls] == ["get_weather", "get_time"]


def test_openai_tool_error_is_sent_back_to_the_model():
    client = FakeClient(
        message(tool_calls=[tool_call("calculator", '{"expression": "1/0"}')]),
        message(content="You can't divide by zero."),
    )
    run, calls = recorder()
    OpenAIEngine(api_key="k", client=client).respond(memory_with("1/0"), run)
    assert "Division by zero" in json.loads(client.requests[1]["messages"][-1]["content"])["error"]


def test_openai_stops_after_max_rounds():
    looping = [message(tool_calls=[tool_call("calculator", '{"expression": "1+1"}')]) for _ in range(MAX_TOOL_ROUNDS)]
    client = FakeClient(*looping, message(content="It's 2."))
    run, calls = recorder()
    assert OpenAIEngine(api_key="k", client=client).respond(memory_with("1+1"), run) == "It's 2."
    assert client.requests[-1]["tool_choice"] == "none"
    assert len(calls) == MAX_TOOL_ROUNDS


def test_openai_errors_become_engine_errors():
    error = RuntimeError("boom")
    error.status_code = 401
    client = FakeClient(error)
    with pytest.raises(EngineError, match="(?s)OpenAI request failed: boom.*OPENAI_API_KEY is wrong"):
        OpenAIEngine(api_key="k", client=client).respond(memory_with("hi"), recorder()[0])


def test_empty_answer_is_an_error():
    client = FakeClient(message(content="  "))
    with pytest.raises(EngineError, match="empty answer"):
        OpenAIEngine(api_key="k", client=client).respond(memory_with("hi"), recorder()[0])


@pytest.mark.parametrize(
    ("status", "text", "hint"),
    [
        (400, "model_not_supported", "none of the inference providers"),
        (403, "forbidden", "Read' token is not enough"),
        (401, "unauthorized", "HF_TOKEN is invalid"),
        (402, "payment required", "credit for this month is used up"),
        (400, "tools are not supported for this model", "does not support tool calling"),
        (500, "server error", ""),
    ],
)
def test_huggingface_hints(status, text, hint):
    error = RuntimeError(text)
    error.status_code = status
    engine = HuggingFaceEngine(api_key="hf_test", client=FakeClient())
    assert hint in engine.hint_for(error)


def test_huggingface_uses_router(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    engine = get_engine("huggingface")
    assert str(engine._client.base_url).rstrip("/") == HF_ROUTER_URL
    assert engine.model == "openai/gpt-oss-20b"


def test_model_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    assert get_engine("openai").model == "gpt-4.1-mini"
    assert get_engine("openai", "gpt-4o").model == "gpt-4o"


def test_missing_key_and_unknown_engine():
    with pytest.raises(EngineError, match="No API key for huggingface"):
        get_engine("huggingface")
    with pytest.raises(EngineError, match="Unknown provider"):
        get_engine("skynet")
    assert ENGINES["rules"].has_key() and not ENGINES["openai"].has_key()


def test_parse_arguments():
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments({"a": 1}) == {"a": 1}
    assert parse_arguments("") == {}
    assert parse_arguments("not json") == {"_raw": "not json"}


def test_clean_reply():
    assert clean_reply("<think>x</think> Hi ") == "Hi"
    assert clean_reply("reasoning</think>Answer") == "Answer"
    assert clean_reply(None) == ""


def test_rules_engine():
    run, calls = recorder()
    assert RulesEngine().respond(memory_with("2 + 2"), run) == "2 + 2 = 4"
    assert RulesEngine().respond(memory_with("1/0"), run).startswith("Sorry, that didn't work. Division by zero")
    assert RulesEngine().respond(ChatMemory(), run).startswith("Say something")


# --- local model ---------------------------------------------------------------------------


def test_parse_tool_calls_qwen_format():
    text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    assert parse_tool_calls(text) == [{"name": "get_weather", "arguments": {"city": "Paris"}}]


def test_parse_tool_calls_variants():
    two = (
        '<tool_call>{"name": "calculator", "arguments": "{\\"expression\\": \\"1+1\\"}"}</tool_call>'
        '<tool_call>{"name": "get_time", "parameters": {"location": "Tokyo"}}'
    )
    assert parse_tool_calls(two) == [
        {"name": "calculator", "arguments": {"expression": "1+1"}},
        {"name": "get_time", "arguments": {"location": "Tokyo"}},
    ]
    bare = '```json\n{"name": "calculator", "arguments": {"expression": "2*3"}}\n```'
    assert parse_tool_calls(bare) == [{"name": "calculator", "arguments": {"expression": "2*3"}}]
    assert parse_tool_calls("The answer is 4.") == []
    assert parse_tool_calls("<tool_call>not json</tool_call>") == []
    assert parse_tool_calls('<tool_call>{"arguments": {}}</tool_call>') == []


class FakeLocal(LocalEngine):
    """LocalEngine with the model replaced by a list of canned outputs."""

    def __init__(self, outputs):
        super().__init__()
        self.outputs = list(outputs)
        self.prompts = []

    def _load(self):
        self._model = object()

    def _generate(self, messages, tools):
        self.prompts.append((json.loads(json.dumps(messages)), tools))
        return self.outputs.pop(0)


def test_local_tool_loop():
    engine = FakeLocal(
        [
            '<tool_call>{"name": "convert_units", '
            '"arguments": {"value": 5, "from_unit": "km", "to_unit": "mi"}}</tool_call>',
            "That is about 3.1 miles.",
        ]
    )
    run, calls = recorder()
    assert engine.respond(memory_with("5 km in miles?"), run) == "That is about 3.1 miles."
    assert calls[0].result["result"] == pytest.approx(3.10686)
    messages, tools = engine.prompts[1]
    assert messages[-2]["tool_calls"][0]["function"]["name"] == "convert_units"
    assert messages[-1]["role"] == "tool"
    assert len(tools) == 4


def test_local_stops_after_max_rounds():
    call = '<tool_call>{"name": "calculator", "arguments": {"expression": "1+1"}}</tool_call>'
    engine = FakeLocal([call] * MAX_TOOL_ROUNDS + ["2"])
    assert engine.respond(memory_with("1+1"), recorder()[0]) == "2"
    assert engine.prompts[-1][1] is None


def test_local_without_packages(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("torch", "transformers"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(EngineError, match="pip install"):
        LocalEngine().respond(memory_with("hi"), recorder()[0])


def test_download_hints():
    class GatedRepoError(Exception):
        pass

    assert "does not exist" in download_hint(Exception("404 Client Error"))
    assert "gated" in download_hint(GatedRepoError("x"))
    assert "Run the same command again" in download_hint(TimeoutError("read timed out"))
