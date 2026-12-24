"""Persistent chat storage for the Streamlit UI.

Chats are kept in a single JSON file (``data/chats.json``) so conversation
history, per-chat LLM context and pending state survive browser refreshes
and server restarts. Each chat is fully independent - switching chats
swaps the whole context.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CHATS_PATH = REPO_ROOT / "data" / "chats.json"
MAX_CHATS = 50
TITLE_LEN = 48


def _empty_chat(chat_id: str) -> dict[str, Any]:
    return {
        "id": chat_id,
        "title": "New chat",
        "created": time.time(),
        "updated": time.time(),
        "turns": [],          # display transcript
        "llm_history": [],    # conversation_history for the agent
        "last_state": None,   # pending AgentState (e.g. pending_write)
        "write_repairs": 0,
        "stats": {"queries": 0, "healed": 0, "fails": 0,
                  "latency_total": 0.0, "providers": {}},
    }


def _load_all() -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(CHATS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _save_all(chats: dict[str, dict[str, Any]]) -> None:
    CHATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Keep the file bounded: drop the oldest chats beyond MAX_CHATS.
    if len(chats) > MAX_CHATS:
        ordered = sorted(chats.values(), key=lambda c: c.get("updated", 0))
        for old in ordered[: len(chats) - MAX_CHATS]:
            chats.pop(old["id"], None)
    CHATS_PATH.write_text(
        json.dumps(chats, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def list_chats() -> list[dict[str, Any]]:
    """All chats, most recently updated first."""
    chats = _load_all()
    return sorted(chats.values(),
                  key=lambda c: c.get("updated", 0), reverse=True)


def get_chat(chat_id: str | None = None) -> dict[str, Any]:
    """Return the chat dict (creating/persisting one if needed)."""
    chats = _load_all()
    if not chat_id or chat_id not in chats:
        chat_id = uuid.uuid4().hex[:12]
        chats[chat_id] = _empty_chat(chat_id)
        _save_all(chats)
    chat = chats[chat_id]
    chat.setdefault("turns", [])
    chat.setdefault("llm_history", [])
    chat.setdefault("stats", _empty_chat(chat_id)["stats"])
    chat.setdefault("write_repairs", 0)
    return chat


def save_chat(chat: dict[str, Any]) -> None:
    """Persist a (mutated) chat dict."""
    chats = _load_all()
    chat["updated"] = time.time()
    if chat.get("turns") and chat.get("title") == "New chat":
        chat["title"] = chat["turns"][0].get("question", "New chat")[
            :TITLE_LEN]
    chats[chat["id"]] = chat
    _save_all(chats)


def delete_chat(chat_id: str) -> None:
    chats = _load_all()
    chats.pop(chat_id, None)
    _save_all(chats)
