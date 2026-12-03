from __future__ import annotations

from utilbot.tools import TOOLS, run_tool, tool_schemas


def test_schemas_match_functions():
    schemas = tool_schemas()
    assert [s["function"]["name"] for s in schemas] == list(TOOLS)
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["type"] == "object"


def test_run_tool_success():
    call = run_tool("calculator", {"expression": "2 + 2"})
    assert call.ok
    assert call.result["result"] == "4"
    assert call.summary == "2 + 2 = 4"
    assert call.signature() == "calculator(expression='2 + 2')"
    assert call.to_message_content()["result"] == "4"


def test_run_tool_bad_input_is_an_error_not_an_exception():
    call = run_tool("calculator", {"expression": "1/0"})
    assert not call.ok
    assert "Division by zero" in call.error
    assert call.to_message_content() == {"error": call.error}


def test_run_tool_wrong_arguments():
    call = run_tool("get_weather", {"town": "Paris"})
    assert not call.ok
    assert "town" in call.error


def test_run_unknown_tool():
    call = run_tool("launch_rocket", {})
    assert not call.ok
    assert "Unknown tool" in call.error
