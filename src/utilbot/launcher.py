"""utilbot-app: start the Streamlit web app without typing the path to app.py."""

from __future__ import annotations

import sys
from pathlib import Path

APP_PATH = Path(__file__).with_name("app.py")
# No usage statistics, and a plain toolbar without the "Deploy" button.
DEFAULT_OPTIONS = ["--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"]


def main() -> int:
    from streamlit.web import cli as streamlit_cli

    # Extra arguments are passed on, e.g. utilbot-app --server.port 8502
    sys.argv = ["streamlit", "run", str(APP_PATH), *DEFAULT_OPTIONS, *sys.argv[1:]]
    return streamlit_cli.main()


if __name__ == "__main__":
    raise SystemExit(main())
