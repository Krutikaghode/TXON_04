from __future__ import annotations

import sys

from utilbot import launcher


def test_launcher_runs_streamlit(monkeypatch):
    seen = {}

    def fake_main():
        seen["argv"] = list(sys.argv)
        return 0

    from streamlit.web import cli as streamlit_cli

    monkeypatch.setattr(streamlit_cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["utilbot-app", "--server.port", "8502"])
    assert launcher.main() == 0
    assert seen["argv"][:3] == ["streamlit", "run", str(launcher.APP_PATH)]
    assert seen["argv"][-2:] == ["--server.port", "8502"]
