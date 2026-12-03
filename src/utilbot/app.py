"""Streamlit chat interface. Start it with ``utilbot-app`` (or ``streamlit run src/utilbot/app.py``)."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from utilbot.assistant import Assistant, Status
from utilbot.engines import DEFAULT_ENGINE, ENGINES, EngineError
from utilbot.memory import DEFAULT_MAX_TURNS
from utilbot.tools import TOOLS

EXAMPLES = [
    "What is 15% of 240?",
    "Weather in Paris",
    "And in Tokyo?",
    "Convert 72 F to C",
    "What time is it in New York?",
    "What did I ask before?",
]

STATUS_ICONS = {"tool_start": "🔧", "tool_done": "✅", "tool_error": "⚠️", "notice": "ℹ️"}


def get_assistant(provider: str, model: str, max_turns: int, fallback: bool) -> tuple[Assistant, str | None]:
    """One assistant per browser session. A new one is made when the settings change."""
    key = (provider, model, max_turns, fallback)
    if st.session_state.get("assistant_key") != key:
        assistant, notice = Assistant.create(provider, model or None, max_turns, fallback=fallback)
        old = st.session_state.get("assistant")
        if old is not None:  # keep the conversation when only the settings change
            for message in old.memory.messages[-max_turns * 2 :]:
                assistant.memory.messages.append(message)
        st.session_state.assistant = assistant
        st.session_state.assistant_notice = notice
        st.session_state.assistant_key = key
    return st.session_state.assistant, st.session_state.assistant_notice


def sidebar() -> tuple[str, str, int, bool]:
    st.sidebar.header("Settings")
    names = list(ENGINES)
    default = os.getenv("UTILBOT_PROVIDER", DEFAULT_ENGINE)
    provider = st.sidebar.selectbox(
        "Provider",
        names,
        index=names.index(default) if default in names else names.index(DEFAULT_ENGINE),
        format_func=lambda name: ENGINES[name].label,
        help="Rule-based needs no key. Local runs a small model on your computer.",
    )
    engine_cls = ENGINES[provider]
    if engine_cls.requires_api_key:
        if engine_cls.has_key():
            st.sidebar.success(f"{engine_cls.api_key_env} found")
        else:
            st.sidebar.warning(f"{engine_cls.api_key_env} not set: answers come from the rule-based engine.")
    model = ""
    if engine_cls.default_model:
        model = st.sidebar.text_input("Model", value="", placeholder=engine_cls.default_model).strip()
    max_turns = st.sidebar.slider("Memory (recent exchanges)", 1, 30, DEFAULT_MAX_TURNS)
    fallback = st.sidebar.toggle("Fall back to rules on errors", value=True)

    if st.sidebar.button("Clear conversation", use_container_width=True):
        st.session_state.chat = []
        if "assistant" in st.session_state:
            st.session_state.assistant.reset()

    with st.sidebar.expander("Helper functions"):
        for tool in TOOLS.values():
            st.markdown(f"**{tool.name}**: {tool.description}")
    return provider, model, max_turns, fallback


def show_statuses(statuses: list[dict]) -> None:
    for item in statuses:
        st.caption(f"{STATUS_ICONS.get(item['kind'], '•')} {item['text']}")


def main() -> None:
    st.set_page_config(page_title="UtilBot", page_icon="🧮", layout="centered")
    load_dotenv()
    st.title("UtilBot")
    st.caption("Ask a question, a calculation, the weather (mock data), the time, or a unit conversion.")

    provider, model, max_turns, fallback = sidebar()
    try:
        assistant, notice = get_assistant(provider, model, max_turns, fallback)
    except EngineError as exc:
        st.error(str(exc))
        st.stop()
    if notice:
        st.info(notice)
    st.caption(f"Answering with: {assistant.engine.description} · remembers the last {max_turns} exchanges")

    chat: list[dict] = st.session_state.setdefault("chat", [])
    for message in chat:
        with st.chat_message(message["role"]):
            if message.get("statuses"):
                show_statuses(message["statuses"])
            st.markdown(message["content"])

    clicked = None
    if not chat:
        columns = st.columns(3)
        for i, example in enumerate(EXAMPLES):
            if columns[i % 3].button(example, key=f"example_{i}", use_container_width=True):
                clicked = example

    prompt = st.chat_input("Type a message") or clicked
    if not prompt:
        return

    chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        statuses: list[dict] = []

        def on_status(status: Status) -> None:
            statuses.append({"kind": status.kind, "text": status.text})
            st.caption(f"{STATUS_ICONS.get(status.kind, '•')} {status.text}")

        with st.spinner("Thinking..."):
            try:
                reply = assistant.ask(prompt, on_status=on_status)
                content = reply.text
            except EngineError as exc:
                content = f"**Error:** {exc}"
        st.markdown(content)
    chat.append({"role": "assistant", "content": content, "statuses": statuses})


main()
