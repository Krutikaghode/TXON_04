"""utilbot: chat with the assistant in the terminal."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable

from utilbot import __version__
from utilbot.assistant import Assistant, Reply, Status
from utilbot.engines import DEFAULT_ENGINE, ENGINES, EngineError
from utilbot.memory import DEFAULT_MAX_TURNS
from utilbot.rules import HELP_TEXT
from utilbot.tools import TOOLS

DEMO_MESSAGES = [
    "Hi, my name is Krutika",
    "What is 12 * (3 + 4) - 5?",
    "Convert 5 km to miles",
    "What's the weather in Pune?",
    "And in London?",
    "What time is it in Tokyo?",
    "What's my name?",
    "What did I ask before?",
]

COMMANDS = """Commands:
  /help      what the assistant can do
  /tools     list the helper functions
  /history   show the messages kept in memory
  /clear     forget the conversation
  /quit      leave (or Ctrl+D)"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="utilbot",
        description=(
            "Chat with an assistant that calls helper functions: a calculator, a weather lookup (mock data), "
            "a clock and a unit converter."
        ),
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=list(ENGINES),
        default=os.getenv("UTILBOT_PROVIDER", DEFAULT_ENGINE),
        help=f"Who writes the replies (default: {DEFAULT_ENGINE}; rules needs no key)",
    )
    parser.add_argument("-m", "--model", help="Model name (also HF_MODEL / OPENAI_MODEL / LOCAL_MODEL in .env)")
    parser.add_argument(
        "--memory",
        type=int,
        default=DEFAULT_MAX_TURNS,
        metavar="N",
        help=f"How many recent exchanges to remember (default {DEFAULT_MAX_TURNS})",
    )
    parser.add_argument("-q", "--question", metavar="TEXT", help="Ask one question, print the answer and exit")
    parser.add_argument("--demo", action="store_true", help="Run a short scripted conversation and exit")
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail instead of answering with the rule-based engine when the provider has no key or fails",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


class Printer:
    """Writes replies and status lines. Status lines are dimmed when the terminal supports colour."""

    def __init__(self, out=None) -> None:
        self.out = out or sys.stdout
        self.color = hasattr(self.out, "isatty") and self.out.isatty() and not os.getenv("NO_COLOR")

    def _style(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def status(self, status: Status) -> None:
        prefix = {"tool_start": "[tool]", "tool_done": "[tool]", "tool_error": "[tool]", "notice": "[note]"}
        code = {"tool_error": "33", "notice": "33"}.get(status.kind, "2")
        print(self._style(f"  {prefix.get(status.kind, '[info]')} {status.text}", code), file=self.out, flush=True)

    def reply(self, reply: Reply) -> None:
        print(f"{self._style('Bot:', '1;36')} {reply.text}", file=self.out, flush=True)

    def line(self, text: str = "") -> None:
        print(text, file=self.out, flush=True)


def handle_command(command: str, assistant: Assistant, printer: Printer) -> bool:
    """Run a /command. Returns False when the user wants to quit."""
    name = command.strip().lower().split()[0]
    if name in ("/quit", "/exit", "/q"):
        return False
    if name == "/help":
        printer.line(HELP_TEXT)
        printer.line(COMMANDS)
    elif name == "/tools":
        for tool in TOOLS.values():
            printer.line(f"- {tool.name}: {tool.description}")
    elif name == "/history":
        if not assistant.memory.messages:
            printer.line("Memory is empty.")
        for message in assistant.memory.messages:
            printer.line(f"{message.role:>9}: {message.content}")
        printer.line(f"({len(assistant.memory.user_messages)} user messages kept, up to {assistant.memory.max_turns})")
    elif name == "/clear":
        assistant.reset()
        printer.line("Memory cleared.")
    else:
        printer.line(f"Unknown command {name}. {COMMANDS}")
    return True


def ask(assistant: Assistant, text: str, printer: Printer) -> Reply:
    reply = assistant.ask(text, on_status=printer.status)
    printer.reply(reply)
    return reply


def chat_loop(assistant: Assistant, printer: Printer, read: Callable[[str], str] = input) -> None:
    printer.line(f"UtilBot is ready, using {assistant.engine.description}. Type /help for ideas, /quit to leave.")
    while True:
        try:
            text = read("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            printer.line("\nGoodbye!")
            return
        if not text:
            continue
        if text.startswith("/"):
            if not handle_command(text, assistant, printer):
                printer.line("Goodbye!")
                return
            continue
        try:
            ask(assistant, text, printer)
        except EngineError as exc:
            printer.line(f"Error: {exc}")


def main(argv: list[str] | None = None, read: Callable[[str], str] = input) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    _load_dotenv()
    printer = Printer()

    if args.memory < 1:
        print("Error: --memory must be 1 or more.", file=sys.stderr)
        return 2
    try:
        assistant, notice = Assistant.create(args.provider, args.model, args.memory, fallback=not args.no_fallback)
    except EngineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if notice:
        printer.status(Status("notice", notice))

    try:
        if args.question:
            ask(assistant, args.question, printer)
        elif args.demo:
            for text in DEMO_MESSAGES:
                printer.line(f"You: {text}")
                ask(assistant, text, printer)
        else:
            chat_loop(assistant, printer, read)
    except EngineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - python-dotenv is a dependency
        return
    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
