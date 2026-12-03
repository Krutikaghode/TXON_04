from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "src" / "utilbot" / "app.py")


def start(provider="Rule-based (no key)"):
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    app.sidebar.selectbox[0].select(provider).run()
    return app


def test_starts_with_examples_and_key_warning():
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    assert not app.exception
    assert app.title[0].value == "UtilBot"
    assert any("HF_TOKEN not set" in w.value for w in app.sidebar.warning)
    assert any("No API key for huggingface" in i.value for i in app.info)
    assert len(app.button) >= 6


def test_chat_shows_status_and_reply():
    app = start()
    app.chat_input[0].set_value("what is 6 * 7?").run()
    assert not app.exception
    captions = [c.value for c in app.caption]
    assert any("Calling calculator(expression='6 * 7')" in c for c in captions)
    assert any("calculator returned: 6 * 7 = 42" in c for c in captions)
    assert app.main.markdown[-1].value == "6 * 7 = 42"


def test_memory_across_messages_and_clear():
    app = start()
    app.chat_input[0].set_value("weather in Paris").run()
    app.chat_input[0].set_value("and in Tokyo?").run()
    assert "Tokyo: 15°C" in app.main.markdown[-1].value
    assert len(app.session_state.chat) == 4
    app.sidebar.button[0].click().run()
    assert app.session_state.chat == []


def test_example_button():
    app = start()
    app.button(key="example_1").click().run()
    assert any("Paris" in m.value for m in app.main.markdown)
