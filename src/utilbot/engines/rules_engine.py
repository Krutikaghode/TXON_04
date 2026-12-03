from __future__ import annotations

from utilbot.engines.base import Engine, ToolRunner
from utilbot.memory import ChatMemory
from utilbot.rules import parse


class RulesEngine(Engine):
    """Answers with regular expressions and keywords. No model, no key, no network."""

    name = "rules"
    label = "Rule-based (no key)"
    requires_api_key = False

    @property
    def description(self) -> str:
        return self.label

    def respond(self, memory: ChatMemory, run_tool: ToolRunner) -> str:
        if not memory.messages or memory.messages[-1].role != "user":
            return "Say something and I'll do my best."
        plan = parse(memory.messages[-1].content, memory)
        if plan.tool is None:
            return plan.reply or ""
        call = run_tool(plan.tool, plan.arguments)
        if call.ok and call.result:
            return str(call.result.get("answer", call.result))
        return f"Sorry, that didn't work. {call.error or ''}".strip()
