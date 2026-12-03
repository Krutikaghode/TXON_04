from __future__ import annotations

import pytest

from utilbot import cli


def run(capsys, *args, inputs=None):
    feed = iter(inputs or [])

    def read(prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    code = cli.main(list(args), read=read)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_question_with_rules(capsys):
    code, out, _ = run(capsys, "-p", "rules", "-q", "what is 6 * 7?")
    assert code == 0
    assert "[tool] Calling calculator(expression='6 * 7')" in out
    assert "[tool] calculator returned: 6 * 7 = 42" in out
    assert "Bot: 6 * 7 = 42" in out


def test_default_provider_without_key_falls_back(capsys):
    code, out, _ = run(capsys, "-q", "hello")
    assert code == 0
    assert "[note] No API key for huggingface" in out
    assert "Bot: Hello!" in out


def test_no_fallback_fails_without_key(capsys):
    code, _, err = run(capsys, "-p", "openai", "--no-fallback", "-q", "hi")
    assert code == 1
    assert "OPENAI_API_KEY" in err


def test_demo(capsys):
    code, out, _ = run(capsys, "-p", "rules", "--demo")
    assert code == 0
    assert "Your name is Krutika." in out
    assert "London: 11°C" in out
    assert out.count("You: ") == len(cli.DEMO_MESSAGES)


def test_chat_loop_with_commands(capsys):
    inputs = [
        "weather in Paris",
        "",
        "and in Berlin?",
        "/history",
        "/tools",
        "/help",
        "/nope",
        "/clear",
        "/history",
        "/quit",
    ]
    code, out, _ = run(capsys, "-p", "rules", inputs=inputs)
    assert code == 0
    assert "UtilBot is ready, using Rule-based (no key)" in out
    assert "Berlin: 8°C" in out
    assert "     user: weather in Paris" in out
    assert "- calculator:" in out
    assert "Unknown command /nope" in out
    assert "Memory cleared." in out
    assert "Memory is empty." in out
    assert out.rstrip().endswith("Goodbye!")


def test_chat_loop_ends_on_eof(capsys):
    code, out, _ = run(capsys, "-p", "rules", inputs=["2+2"])
    assert code == 0
    assert "Bot: 2+2 = 4" in out
    assert "Goodbye!" in out


def test_invalid_memory(capsys):
    code, _, err = run(capsys, "-p", "rules", "--memory", "0", "-q", "hi")
    assert code == 2
    assert "--memory" in err


def test_provider_from_environment(monkeypatch, capsys):
    monkeypatch.setenv("UTILBOT_PROVIDER", "rules")
    code, out, _ = run(capsys, "-q", "hi")
    assert "[note]" not in out


def test_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "utilbot 0.1.0" in capsys.readouterr().out


def test_printer_colors():
    class Tty:
        def __init__(self):
            self.text = ""

        def isatty(self):
            return True

        def write(self, text):
            self.text += text

        def flush(self):
            pass

    import os

    os.environ.pop("NO_COLOR", None)
    out = Tty()
    printer = cli.Printer(out)
    printer.status(cli.Status("tool_start", "Calling x()"))
    assert "\033[2m" in out.text
