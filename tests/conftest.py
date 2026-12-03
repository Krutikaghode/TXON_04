from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    """Tests never use real keys or call a real API."""
    for name in ("HF_TOKEN", "HF_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL", "LOCAL_MODEL", "UTILBOT_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    # Keep a developer's .env out of the tests.
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
