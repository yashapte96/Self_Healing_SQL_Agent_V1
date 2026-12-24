"""One-command launcher: starts the FastAPI backend + React frontend.

Usage:
    python app.py

Serves the built React app (frontend/dist) and the REST API on
http://localhost:8000. If the frontend has not been built yet, run:
    cd frontend && npm install && npm run build
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DIST = REPO_ROOT / "frontend" / "dist" / "index.html"


def main() -> int:
    if not DIST.exists():
        print("Frontend not built yet. Run:")
        print("    cd frontend && npm install && npm run build")
        print("then re-run `python app.py`.\n")
        return 1
    print("Starting Self-Healing SQL Agent...")
    print("Open http://localhost:8000 in your browser.")
    print("Press Ctrl+C to stop.\n")
    return subprocess.call([
        sys.executable, "-m", "uvicorn", "backend.app:app",
        "--host", "0.0.0.0", "--port", "8000",
    ], cwd=REPO_ROOT)


if __name__ == "__main__":
    sys.exit(main())
