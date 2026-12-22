"""One-command launcher: starts the Streamlit UI (frontend + agent backend).

Usage:
    python app.py

The Streamlit app embeds the full agent backend (LLM client, LangGraph
state machine, database backends) in-process - no separate server needed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
APP_PATH = REPO_ROOT / "ui" / "app.py"


def main() -> int:
    if not APP_PATH.exists():
        print(f"UI script not found: {APP_PATH}")
        return 1
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP_PATH),
        "--server.headless", "true",
    ]
    print("Starting Self-Healing SQL Agent UI...")
    print("The agent backend (LLM + LangGraph + DB) runs inside this process.")
    print("Press Ctrl+C to stop.\n")
    return subprocess.call(cmd, cwd=REPO_ROOT)


if __name__ == "__main__":
    sys.exit(main())
