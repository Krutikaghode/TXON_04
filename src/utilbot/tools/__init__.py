"""The helper functions the assistant can call, with the JSON schemas that describe them to a model."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from utilbot.tools.calculator import CalculatorError, calculate
from utilbot.tools.clock import ClockError, get_time
from utilbot.tools.units import UnitError, convert_units
from utilbot.tools.weather import WeatherError, get_weather

# Errors a tool raises for bad input. They are reported back to the user or model, not crashed on.
TOOL_ERRORS = (CalculatorError, ClockError, UnitError, WeatherError, TypeError, ValueError)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        """The tool in the OpenAI function-calling format (also used by Hugging Face and local models)."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in [
        Tool(
            name="calculator",
            description=(
                "Evaluate an arithmetic expression exactly. Use it for any math instead of calculating "
                "yourself. Supports + - * / // % ** ^, parentheses, sqrt, log, sin, cos, tan, "
                "factorial, pi and e."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The expression, e.g. (3 + 4) * 2 or sqrt(81)"}
                },
                "required": ["expression"],
            },
            function=calculate,
        ),
        Tool(
            name="get_weather",
            description=(
                "Get the current weather for a city. This is a demo with mock data, so say that the "
                "values are not a real forecast."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. Paris"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Default celsius"},
                },
                "required": ["city"],
            },
            function=get_weather,
        ),
        Tool(
            name="get_time",
            description=(
                "Get the current date, time and weekday in a city or IANA time zone, or locally when no "
                "location is given."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or time zone, e.g. Tokyo or Europe/Berlin. Omit for local time.",
                    }
                },
                "required": [],
            },
            function=get_time,
        ),
        Tool(
            name="convert_units",
            description=(
                "Convert a value between units of length, mass, volume, speed, time, data size or "
                "temperature, e.g. 5 km to miles or 100 F to C."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "The number to convert"},
                    "from_unit": {"type": "string", "description": "Unit to convert from, e.g. km, lb, F"},
                    "to_unit": {"type": "string", "description": "Unit to convert to, e.g. miles, kg, C"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
            function=convert_units,
        ),
    ]
}


def tool_schemas() -> list[dict[str, Any]]:
    return [tool.schema() for tool in TOOLS.values()]


@dataclass
class ToolCall:
    """One call of a helper function, with what came back. Shown to the user as a status line."""

    name: str
    arguments: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def summary(self) -> str:
        if self.error:
            return f"error: {self.error}"
        return str((self.result or {}).get("answer", self.result))

    def signature(self) -> str:
        args = ", ".join(f"{key}={value!r}" for key, value in self.arguments.items())
        return f"{self.name}({args})"

    def to_message_content(self) -> dict[str, Any]:
        """What the model sees as the tool's reply."""
        return self.result if self.ok and self.result is not None else {"error": self.error}


def run_tool(name: str, arguments: dict[str, Any] | None) -> ToolCall:
    """Run a helper by name. Bad input becomes an error on the ToolCall instead of an exception."""
    arguments = dict(arguments or {})
    call = ToolCall(name=name, arguments=arguments)
    tool = TOOLS.get(name)
    started = time.perf_counter()
    if tool is None:
        call.error = f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}."
    else:
        try:
            call.result = tool.function(**arguments)
        except TOOL_ERRORS as exc:
            call.error = str(exc)
    call.seconds = time.perf_counter() - started
    return call


__all__ = [
    "TOOLS",
    "Tool",
    "ToolCall",
    "calculate",
    "convert_units",
    "get_time",
    "get_weather",
    "run_tool",
    "tool_schemas",
]
