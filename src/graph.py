"""LangGraph state machine for the self-healing SQL agent.

Nodes: generate_sql -> execute_sql -> should_continue (conditional routing).
Security is enforced by multiple independent layers; regex keyword checks are
only a first-pass filter, never the sole boundary.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph

from src.llm_client import LLMClient
from src.schemas import AgentState, AttemptRecord

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "enterprise.db"

# First-pass keyword filter (NOT the security boundary - the SQLite
# authorizer and read-only connection are the real enforcement).
_FORBIDDEN_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|UPSERT|MERGE|"
    r"PRAGMA|ATTACH|DETACH|VACUUM|REINDEX|TRUNCATE|GRANT|REVOKE|"
    r"BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|EXPLAIN\s+QUERY\s+PLAN)\b",
    re.IGNORECASE,
)
_ALLOWED_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)

# SQLite authorizer action codes we permit. Everything else is denied.
_ALLOWED_AUTH_ACTIONS = {
    sqlite3.SQLITE_SELECT,     # 21
    sqlite3.SQLITE_READ,       # 20
    sqlite3.SQLITE_FUNCTION,   # 31
    sqlite3.SQLITE_RECURSIVE,  # 33
}


class SecurityViolationError(Exception):
    """Raised when SQL violates the read-only policy."""


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve a database path relative to the repo root, never the CWD."""
    if db_path is None:
        env_path = os.getenv("DATABASE_PATH")
        path = Path(env_path) if env_path else DEFAULT_DB_PATH
    else:
        path = Path(db_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def inspect_schema(db_path: Path) -> str:
    """Dynamically discover tables, columns, types and foreign keys."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        sections = []
        for table in tables:
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            col_defs = ", ".join(
                f"{c[1]} {c[2]}{' PRIMARY KEY' if c[5] else ''}" for c in cols
            )
            fks = conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            fk_defs = "; ".join(
                f"FOREIGN KEY ({f[3]}) REFERENCES {f[2]}({f[4]})" for f in fks
            )
            section = f"Table {table}: {col_defs}"
            if fk_defs:
                section += f" | {fk_defs}"
            sections.append(section)
        return "\n".join(sections)
    finally:
        conn.close()


def _authorizer(action: int, arg1: str | None, arg2: str | None,
                db_name: str | None, source: str | None) -> int:
    """SQLite authorizer: whitelist-only read access."""
    if action in _ALLOWED_AUTH_ACTIONS:
        return sqlite3.SQLITE_OK
    logger.warning("SQLite authorizer denied action=%s arg1=%s arg2=%s",
                   action, arg1, arg2)
    return sqlite3.SQLITE_DENY


def _strip_sql(sql: str) -> str:
    text = sql.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    return text


def validate_read_only_sql(sql: str) -> str:
    """First-pass validation: single statement, SELECT/WITH only, no write keywords."""
    cleaned = _strip_sql(sql)
    if not cleaned:
        raise SecurityViolationError("Empty SQL statement.")
    if ";" in cleaned:
        raise SecurityViolationError("Multiple SQL statements are not allowed.")
    if not _ALLOWED_START.match(cleaned):
        raise SecurityViolationError("Only SELECT (or WITH ... SELECT) statements are allowed.")
    match = _FORBIDDEN_PATTERN.search(cleaned)
    if match:
        raise SecurityViolationError(
            f"Forbidden keyword '{match.group(0).upper()}' - only read-only queries allowed."
        )
    return cleaned


def execute_sql_safely(
    db_path: Path,
    sql: str,
    *,
    max_rows: int | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Execute SQL under read-only URI, authorizer, timeout and row-limit guards."""
    cleaned = validate_read_only_sql(sql)
    max_rows = max_rows or int(os.getenv("MAX_RESULT_ROWS", "200"))
    timeout = timeout_seconds or float(os.getenv("QUERY_TIMEOUT_SECONDS", "10"))

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.set_authorizer(_authorizer)
    start = time.monotonic()

    def _progress() -> int:
        # Abort the query if it exceeds the configured wall-clock timeout.
        return 1 if (time.monotonic() - start) > timeout else 0

    conn.set_progress_handler(_progress, 1000)
    try:
        cursor = conn.execute(cleaned)
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        return {
            "columns": columns,
            "rows": [list(r) for r in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def _record_attempt(state: AgentState, *, sql: str, reasoning: str = "",
                    provider: str | None = None, model: str | None = None,
                    error: str | None = None, row_count: int | None = None) -> AttemptRecord:
    return {
        "attempt": len(state.get("attempt_history", [])) + 1,
        "provider": provider,
        "model": model,
        "sql": sql,
        "reasoning": reasoning,
        "error": error,
        "row_count": row_count,
    }


def generate_sql_node(state: AgentState, llm: LLMClient, db_path: Path) -> dict[str, Any]:
    """Node 1: inspect schema, call LLM, record SQL + provider metadata."""
    question = state["user_question"]
    schema = state.get("database_schema")
    if not schema:
        schema = inspect_schema(db_path)
    result = llm.generate(
        question,
        schema,
        previous_sql=state.get("generated_sql"),
        error_message=state.get("error_message"),
    )
    history = list(state.get("attempt_history", []))
    history.append(_record_attempt(
        state, sql=result.response.sql_query, reasoning=result.response.reasoning,
        provider=result.provider, model=result.model,
    ))
    return {
        "database_schema": schema,
        "generated_sql": result.response.sql_query,
        "reasoning": result.response.reasoning,
        "tables_used": result.response.tables_used,
        "provider_used": result.provider,
        "model_used": result.model,
        "attempt_history": history,
        "error_message": None,
    }


def execute_sql_node(state: AgentState, db_path: Path) -> dict[str, Any]:
    """Node 2: run the generated SQL under all read-only guards."""
    sql = state.get("generated_sql", "")
    history = list(state.get("attempt_history", []))
    try:
        result = execute_sql_safely(db_path, sql)
        history.append(_record_attempt(
            state, sql=sql, row_count=result["row_count"],
            reasoning=state.get("reasoning", ""),
            provider=state.get("provider_used"), model=state.get("model_used"),
        ))
        return {
            "query_results": result,
            "execution_status": "success",
            "security_violation": False,
            "attempt_history": history,
            "healed": bool(state.get("retry_count", 0) > 0),
        }
    except SecurityViolationError as exc:
        history.append(_record_attempt(
            state, sql=sql, error=str(exc),
            provider=state.get("provider_used"), model=state.get("model_used"),
        ))
        return {
            "error_message": str(exc),
            "execution_status": "security_violation",
            "security_violation": True,
            "attempt_history": history,
        }
    except (sqlite3.Error, TimeoutError) as exc:
        history.append(_record_attempt(
            state, sql=sql, error=str(exc),
            provider=state.get("provider_used"), model=state.get("model_used"),
        ))
        return {
            "error_message": str(exc),
            "execution_status": "error",
            "security_violation": False,
            "attempt_history": history,
            "retry_count": state.get("retry_count", 0) + 1,
        }


def should_continue(state: AgentState) -> str:
    """Node 3: route to END, back to generate_sql, or terminate on failure."""
    status = state.get("execution_status")
    if status == "success":
        return END
    if state.get("security_violation"):
        logger.warning("Terminating: security violation - no LLM bypass allowed.")
        return END
    max_retries = state.get("max_retries", 3)
    retry_count = state.get("retry_count", 0)
    if status == "error" and retry_count < max_retries:
        return "generate_sql"
    return END


def build_agent(
    db_path: str | Path | None = None,
    *,
    llm: LLMClient | None = None,
    max_retries: int = 3,
) -> Any:
    """Compile the LangGraph agent. `llm` can be injected for tests."""
    path = resolve_db_path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}")
    if llm is None:
        provider = os.getenv("LLM_PROVIDER", "groq")
        llm = LLMClient(primary=provider)
    max_retries = max(0, min(max_retries, 3))

    graph = StateGraph(AgentState)
    graph.add_node("generate_sql", lambda s: generate_sql_node(s, llm, path))
    graph.add_node("execute_sql", lambda s: execute_sql_node(s, path))
    graph.set_entry_point("generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_conditional_edges(
        "execute_sql",
        should_continue,
        {"generate_sql": "generate_sql", END: END},
    )
    return graph.compile()


def run_agent(
    question: str,
    *,
    db_path: str | Path | None = None,
    provider: str = "groq",
    max_retries: int = 3,
    llm: LLMClient | None = None,
) -> AgentState:
    """Convenience wrapper: build the graph and run one question."""
    client = llm or LLMClient(primary=provider)
    agent = build_agent(db_path, llm=client, max_retries=max_retries)
    initial: AgentState = {
        "user_question": question,
        "db_path": str(resolve_db_path(db_path)),
        "retry_count": 0,
        "max_retries": max_retries,
        "attempt_history": [],
        "execution_status": "pending",
        "security_violation": False,
        "healed": False,
    }
    result: AgentState = agent.invoke(initial)
    return result
