"""FastAPI backend for the self-healing SQL agent.

Wraps the existing agent (LangGraph + LLM providers + DB backends) and the
persistent chat store in REST endpoints. Also serves the built React
frontend from ``frontend/dist`` when present.

Run directly:
    python -m uvicorn backend.app:app --reload
or via the root launcher:
    python app.py
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from src import chat_store  # noqa: E402
from src.db import resolve_target  # noqa: E402
from src.graph import confirm_pending_write, run_agent  # noqa: E402

load_dotenv()

app = FastAPI(title="Self-Healing SQL Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------ Helpers ------------------------------------

def _whitelist(spec: str) -> None:
    """Add the spec to RW_ALLOWED_TARGETS for this process."""
    current = {i.strip() for i in os.getenv("RW_ALLOWED_TARGETS", "").split(",")
               if i.strip()}
    target = resolve_target(spec)
    current.add(target.location)
    current.add(target.spec)
    os.environ["RW_ALLOWED_TARGETS"] = ",".join(sorted(current))


def _schema_tables(schema: str) -> dict[str, dict[str, Any]]:
    """Parse 'Table name: cols | fks' lines into structured table info."""
    tables: dict[str, dict[str, Any]] = {}
    for line in schema.splitlines():
        if not line.startswith("Table "):
            continue
        name, _, rest = line[6:].partition(":")
        cols_text, _, fks_text = rest.partition(" | ")
        columns = []
        for col_def in cols_text.split(", "):
            col_def = col_def.strip()
            if not col_def:
                continue
            is_pk = "PRIMARY KEY" in col_def.upper()
            clean = col_def.upper().replace("PRIMARY KEY", "").strip()
            parts = clean.split(None, 1)
            columns.append({
                "name": parts[0],
                "type": parts[1] if len(parts) > 1 else "",
                "pk": "yes" if is_pk else "",
            })
        tables[name.strip()] = {"columns": columns,
                                "foreign_keys": fks_text.strip()}
    return tables


def _record_turn(chat: dict[str, Any], question: str, state: dict[str, Any],
                 latency: float | None = None) -> None:
    """Append a turn to the chat transcript (all terminal states)."""
    status_now = state.get("execution_status")
    if status_now == "pending_write":
        # No transcript/stats yet, but the pending state must be stored so
        # the confirm/discard endpoints can find it.
        chat["last_state"] = state
        chat["llm_history"] = state.get("conversation_history", [])
        return
    stats = chat["stats"]
    stats["queries"] += 1
    if latency:
        stats["latency_total"] += latency
    if state.get("healed"):
        stats["healed"] += 1
    if status_now not in ("success", "pending_write"):
        stats["fails"] += 1
    pu = state.get("provider_used") or "?"
    stats["providers"][pu] = stats["providers"].get(pu, 0) + 1

    is_ok = status_now == "success"
    chat["turns"].append({
        "id": uuid.uuid4().hex,
        "question": question,
        "sql": state.get("generated_sql"),
        "summary": state.get("result_summary") if is_ok else None,
        "note": (state.get("error_message") or f"Query failed "
                 f"({status_now})") if not is_ok else None,
        "status": status_now,
        "row_count": (state.get("query_results") or {}).get(
            "row_count", 0),
    })
    chat["llm_history"] = state.get("conversation_history", [])
    chat["last_state"] = state
    chat["write_repairs"] = 0


def _chat_summary(chat: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": chat["id"],
        "title": chat.get("title", "New chat"),
        "updated": chat.get("updated", 0),
        "turn_count": len(chat.get("turns", [])),
    }


def _public_chat(chat: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": chat["id"],
        "title": chat.get("title", "New chat"),
        "turns": chat.get("turns", []),
        "stats": chat.get("stats"),
        "last_state": chat.get("last_state"),
        "write_repairs": chat.get("write_repairs", 0),
    }


def _run_repair(chat: dict[str, Any], state: dict[str, Any],
                provider: str, max_retries: int,
                allow_writes: bool, write_error: str) -> dict[str, Any]:
    """Regenerate a failed write once with the DB error as feedback."""
    try:
        state = run_agent(
            state.get("user_question", ""),
            db_spec=state.get("db_spec"),
            provider=provider,
            max_retries=max_retries,
            allow_writes=allow_writes,
            history=chat["llm_history"],
            previous_sql=(state.get("pending_write") or {}).get("sql")
                         or state.get("generated_sql"),
            repair_error=write_error,
        )
        chat["last_state"] = state
        chat["llm_history"] = state.get("conversation_history", [])
        r_status = state.get("execution_status")
        if r_status != "pending_write":
            chat["turns"].append({
                "id": uuid.uuid4().hex,
                "question": state.get("user_question", ""),
                "sql": state.get("generated_sql"),
                "summary": None,
                "note": state.get("error_message")
                        or f"Repair failed ({r_status})",
                "status": r_status or "failed",
                "row_count": 0,
            })
        return state
    except Exception as exc:
        raise HTTPException(500, f"Write failed and repair errored: {exc}") from exc


# ------------------------------ Models -------------------------------------

class AskRequest(BaseModel):
    question: str
    db_spec: str | None = None
    provider: str = "auto"
    allow_writes: bool = False
    max_retries: int = 3


class ConfirmRequest(BaseModel):
    db_spec: str | None = None
    provider: str = "auto"
    allow_writes: bool = False
    max_retries: int = 3


class ConnectionRequest(BaseModel):
    db_spec: str | None = None


# ------------------------------ Endpoints ----------------------------------

@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/chats")
def list_chats() -> list[dict[str, Any]]:
    chats = [c for c in chat_store.list_chats() if c.get("turns")]
    return [_chat_summary(c) for c in chats]


@app.post("/api/chats")
def create_chat() -> dict[str, Any]:
    chat = chat_store.get_chat()
    chat_store.save_chat(chat)
    return _public_chat(chat)


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str) -> dict[str, Any]:
    chat = chat_store.get_chat(chat_id)
    return _public_chat(chat)


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str) -> dict[str, str]:
    chat_store.delete_chat(chat_id)
    return {"status": "deleted"}


@app.post("/api/chats/{chat_id}/ask")
def ask(chat_id: str, req: AskRequest) -> dict[str, Any]:
    chat = chat_store.get_chat(chat_id)
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Empty question")

    try:
        target = resolve_target(req.db_spec.strip() or None)
    except Exception as exc:
        raise HTTPException(400, f"Invalid database spec: {exc}") from exc

    spec = target.spec
    if req.allow_writes:
        _whitelist(spec)
        target = resolve_target(spec)

    start = time.monotonic()
    try:
        state = run_agent(
            question,
            db_spec=spec,
            provider=req.provider,
            max_retries=req.max_retries,
            allow_writes=req.allow_writes,
            history=chat["llm_history"],
        )
    except Exception as exc:
        raise HTTPException(500, f"Agent failed: {exc}") from exc
    latency = time.monotonic() - start

    _record_turn(chat, question, state, latency)
    state["_latency"] = latency
    chat_store.save_chat(chat)
    return {"state": state, "chat": _public_chat(chat)}


@app.post("/api/chats/{chat_id}/confirm")
def confirm(chat_id: str, req: ConfirmRequest) -> dict[str, Any]:
    chat = chat_store.get_chat(chat_id)
    state = chat.get("last_state")
    if not state or state.get("execution_status") != "pending_write":
        raise HTTPException(400, "No pending write to confirm")

    if req.allow_writes:
        _whitelist(state.get("db_spec") or "")

    try:
        update = confirm_pending_write(state)
        state.update(update)
    except Exception as exc:
        # Self-heal once: regenerate with the exact DB error as feedback.
        repairs = chat.get("write_repairs", 0)
        if repairs < 1:
            chat["write_repairs"] = repairs + 1
            chat["last_state"] = state
            chat_store.save_chat(chat)
            state = _run_repair(chat, state, req.provider,
                                req.max_retries, req.allow_writes,
                                str(exc))
            chat_store.save_chat(chat)
            return {"state": state, "chat": _public_chat(chat)}
        raise HTTPException(500, f"Write failed: {exc}") from exc

    results = state.get("query_results") or {}
    chat["turns"].append({
        "id": uuid.uuid4().hex,
        "question": state.get("user_question", ""),
        "sql": state.get("generated_sql"),
        "summary": f"Write executed — {results.get('row_count', 0)} "
                   "row(s) affected.",
        "status": "success",
        "row_count": results.get("row_count", 0),
    })
    chat["last_state"] = state
    chat_store.save_chat(chat)
    return {"state": state, "chat": _public_chat(chat)}


@app.post("/api/chats/{chat_id}/discard")
def discard(chat_id: str) -> dict[str, Any]:
    chat = chat_store.get_chat(chat_id)
    state = chat.get("last_state")
    if state and state.get("execution_status") == "pending_write":
        chat["turns"].append({
            "id": uuid.uuid4().hex,
            "question": state.get("user_question", ""),
            "sql": state.get("generated_sql"),
            "summary": None,
            "note": "Write request discarded.",
            "status": "failed",
            "row_count": 0,
        })
        chat["last_state"] = None
        chat_store.save_chat(chat)
    return {"chat": _public_chat(chat)}


@app.post("/api/test-connection")
def test_connection(req: ConnectionRequest) -> dict[str, Any]:
    try:
        target = resolve_target(req.db_spec.strip() or None)
        schema = target.backend.inspect_schema()
        n = sum(1 for line in schema.splitlines()
                if line.startswith("Table "))
        return {"ok": True,
                "message": f"Connected ({target.kind} · "
                           f"{target.dialect.split(':')[0].strip()}) — "
                           f"{n} table(s) found."}
    except Exception as exc:
        return {"ok": False, "message": str(exc)}


@app.get("/api/schema")
def schema(db_spec: str | None = None) -> dict[str, Any]:
    try:
        target = resolve_target((db_spec or "").strip() or None)
        text = target.backend.inspect_schema()
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "dialect": target.dialect,
        "tables": _schema_tables(text),
    }


# ------------------------- Static frontend ---------------------------------

DIST = REPO_ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"),
              name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        # API routes are registered above; anything else serves index.html
        # so client-side routing works.
        candidate = DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")
