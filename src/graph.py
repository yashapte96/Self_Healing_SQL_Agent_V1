"""LangGraph state machine for the self-healing SQL agent.

Nodes: generate_sql -> execute_sql -> should_continue (conditional routing).

Read path: SELECT/WITH only, enforced by keyword checks plus engine-level
guardrails (SQLite authorizer / read-only transactions).

Write path: INSERT/UPDATE/DELETE is allowed ONLY when (a) the target is
whitelisted via RW_ALLOWED_TARGETS, (b) the run was started with
allow_writes=True, and (c) a human confirmed the exact SQL. Writes never
auto-execute; they park in ``pending_write`` until confirm_pending_write()
is called. DDL is never permitted anywhere.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph

from src.db import (
    DBTarget,
    SecurityViolationError,
    classify_statement,
    is_admin_sql,
    is_write_request,
    resolve_target,
    split_sql_statements,
    validate_readonly_sql,
)
from src.llm_client import LLMClient
from src.schemas import AgentState, AttemptRecord

logger = logging.getLogger(__name__)

# Backward-compatible wrappers (tests and callers import these from
# src.graph; implementations live in src.db).
def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Backward-compatible helper: resolve a spec to a filesystem path.

    For non-SQLite URLs the raw spec is returned as a Path (callers should
    prefer resolve_target() for engine-aware handling).
    """
    target = resolve_target(db_path)
    return Path(target.location)


def inspect_schema(db_path: Path) -> str:
    from src.db import inspect_sqlite_schema
    return inspect_sqlite_schema(db_path)


def execute_sql_safely(db_path: Path, sql: str, **kwargs: Any) -> dict[str, Any]:
    """Backward-compatible wrapper around SQLiteBackend.execute_readonly."""
    from src.db import SQLiteBackend
    return SQLiteBackend(db_path).execute_readonly(sql)


validate_read_only_sql = validate_readonly_sql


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


def generate_sql_node(state: AgentState, llm: LLMClient, target: DBTarget) -> dict[str, Any]:
    """Node 1: inspect schema, call LLM, record SQL + provider metadata."""
    question = state["user_question"]
    schema = state.get("database_schema")
    if not schema:
        schema = target.backend.inspect_schema()
    write_mode = bool(state.get("allow_writes")) and target.rw_allowed
    result = llm.generate(
        question,
        schema,
        previous_sql=state.get("generated_sql"),
        error_message=state.get("error_message"),
        write_mode=write_mode,
        dialect=target.dialect,
        conversation_history=state.get("conversation_history"),
    )
    history = list(state.get("attempt_history", []))
    history.append(_record_attempt(
        state, sql=result.response.sql_query, reasoning=result.response.reasoning,
        provider=result.provider, model=result.model,
    ))
    update: dict[str, Any] = {
        "database_schema": schema,
        "generated_sql": result.response.sql_query,
        "reasoning": result.response.reasoning,
        "tables_used": result.response.tables_used,
        "provider_used": result.provider,
        "model_used": result.model,
        "attempt_history": history,
        "error_message": None,
        "pending_write": None,
        "verification": None,
        "result_summary": None,
    }
    if state.get("attempt_history"):
        # This generation is a self-healing retry.
        update["retry_count"] = state.get("retry_count", 0) + 1
    return update


def execute_sql_node(state: AgentState, target: DBTarget) -> dict[str, Any]:
    """Node 2: run the generated SQL under all policy guardrails."""
    sql = state.get("generated_sql", "")
    history = [dict(h) for h in state.get("attempt_history", [])]

    # --- Write statements: opt-in + whitelist + confirmation gate -----------
    statements = split_sql_statements(sql)
    multi = len(statements) > 1
    kinds = {classify_statement(s) for s in statements} if multi else set()
    # Batches are only allowed when EVERY statement is a write/admin op
    # (writes) or EVERY statement is a read (multi-part questions) -
    # reads and writes can never be mixed.
    write_batch = multi and kinds <= {"write", "admin"}
    read_batch = multi and kinds == {"read"}
    if is_write_request(sql) or is_admin_sql(sql) or write_batch:
        if multi and not write_batch:
            history[-1]["error"] = (
                "Mixed/multi-statement batch rejected: every statement "
                "must be a write or admin operation."
            )
            return {
                "error_message": "Mixed SQL batch is not allowed.",
                "execution_status": "security_violation",
                "security_violation": True,
                "attempt_history": history,
            }
        if not state.get("allow_writes") or not target.rw_allowed:
            reason = (
                "writes not enabled for this run (--allow-writes / UI checkbox)"
                if not state.get("allow_writes")
                else "target is not whitelisted for writes"
            )
            history[-1]["error"] = f"Write blocked: {reason}"
            return {
                "error_message": f"Write blocked: {reason}",
                "execution_status": "security_violation",
                "security_violation": True,
                "attempt_history": history,
            }
        if not state.get("write_confirmed"):
            history[-1]["error"] = "Write blocked: awaiting user confirmation"
            return {
                "error_message": "Write awaiting user confirmation",
                "execution_status": "pending_write",
                "security_violation": False,
                "pending_write": {"sql": sql, "reason": "awaiting confirmation"},
                "attempt_history": history,
            }
        try:
            if multi:
                result = target.backend.execute_write_batch(sql)
            else:
                result = target.backend.execute_write(sql)
        except Exception as exc:
            history[-1]["error"] = str(exc)
            return {
                "error_message": str(exc),
                "execution_status": "error",
                "security_violation": False,
                "attempt_history": history,
            }
        history[-1].update(row_count=result["row_count"])
        return {
            "query_results": result,
            "execution_status": "success",
            "security_violation": False,
            "pending_write": None,
            "attempt_history": history,
            "healed": bool(state.get("retry_count", 0) > 0),
        }

    # --- Read statements (single or all-read batch) ------------------------
    try:
        if read_batch:
            result = target.backend.execute_read_batch(sql)
        else:
            result = target.backend.execute_readonly(sql)
        if history:
            history[-1].update(row_count=result["row_count"])
        return {
            "query_results": result,
            "execution_status": "success",
            "security_violation": False,
            "attempt_history": history,
            "healed": bool(state.get("retry_count", 0) > 0),
        }
    except SecurityViolationError as exc:
        if history:
            history[-1].update(error=str(exc))
        return {
            "error_message": str(exc),
            "execution_status": "security_violation",
            "security_violation": True,
            "attempt_history": history,
        }
    except Exception as exc:
        if history:
            history[-1].update(error=str(exc))
        return {
            "error_message": str(exc),
            "execution_status": "error",
            "security_violation": False,
            "attempt_history": history,
        }


def verify_and_summarize_node(state: AgentState, llm: LLMClient) -> dict[str, Any]:
    """Node 3: semantic verification + plain-English summary (reads only).

    A "fail" verdict feeds back into generate_sql as healing feedback while
    retries remain; the executed results are still preserved in state.
    """
    # Record EVERY completed turn for multi-turn memory - reads, writes,
    # pending confirmations and failures - so follow-up questions keep
    # context ("now insert into the table we just created").
    status = state.get("execution_status")
    if status in ("success", "pending_write", "error",
                  "security_violation", "failed"):
        history = list(state.get("conversation_history", []))
        history.append({
            "question": state["user_question"],
            "sql": state.get("generated_sql", ""),
            "row_count": (state.get("query_results") or {}).get(
                "row_count", 0),
            "status": status,
        })
        base_update: dict[str, Any] = {
            "conversation_history": history[-20:],
        }
    else:
        base_update = {}

    if status != "success":
        return base_update
    results = state.get("query_results") or {}
    if results.get("write"):
        return base_update

    verify_fn = getattr(llm, "verify_sql", None)
    summarize_fn = getattr(llm, "summarize_results", None)
    update: dict[str, Any] = {}
    verification = None

    # Read batches return heterogeneous sections - flatten them into a
    # digest the verifier/summarizer can reason about.
    sections = results.get("sections") or []
    if sections:
        v_columns = ["section", "detail"]
        v_rows = [
            [f"Query {i}",
             f"columns={s.get('columns')} rows={s.get('rows', [])[:5]} "
             f"({s.get('row_count', 0)} total)"]
            for i, s in enumerate(sections, 1)
        ]
    else:
        v_columns = results.get("columns", [])
        v_rows = results.get("rows", [])

    if verify_fn is not None:
        try:
            verification = verify_fn(
                state["user_question"],
                state.get("generated_sql", ""),
                state.get("database_schema", ""),
                v_rows,
                v_columns,
            )
        except Exception as exc:
            logger.warning("Semantic verification failed: %s", exc)
            verification = {"verdict": "pass", "explanation": "unavailable"}
        update["verification"] = verification

    verdict = (verification or {}).get("verdict", "pass")
    if verdict == "fail":
        explanation = (verification or {}).get("explanation", "")
        update["error_message"] = f"Semantic check failed: {explanation}"
        update.update(base_update)
        return update

    if summarize_fn is not None:
        try:
            summary = summarize_fn(
                state["user_question"],
                state.get("generated_sql", ""),
                v_columns,
                v_rows,
                results.get("row_count", 0),
            )
            update["result_summary"] = summary.get("summary", "")
        except Exception as exc:
            logger.warning("Result summarization failed: %s", exc)

    update.update(base_update)
    return update


def should_continue(state: AgentState) -> str:
    """Node 4: route to END, back to generate_sql, or terminate."""
    status = state.get("execution_status")
    verdict = (state.get("verification") or {}).get("verdict")
    max_retries = state.get("max_retries", 3)
    retry_count = state.get("retry_count", 0)
    if status == "success" and verdict == "fail" and retry_count < max_retries:
        return "generate_sql"
    if status in ("success", "pending_write"):
        return END
    if state.get("security_violation"):
        logger.warning("Terminating: security violation - no LLM bypass allowed.")
        return END
    if status == "error" and retry_count < max_retries:
        return "generate_sql"
    return END


def build_agent(
    db_spec: str | Path | None = None,
    *,
    llm: LLMClient | None = None,
    max_retries: int = 3,
    allow_writes: bool = False,
) -> Any:
    """Compile the LangGraph agent. `llm` can be injected for tests."""
    target = resolve_target(db_spec)
    if target.kind == "sqlite" and not Path(target.location).exists():
        raise FileNotFoundError(f"Database not found: {target.location}")
    if llm is None:
        provider = os.getenv("LLM_PROVIDER", "auto")
        llm = LLMClient(primary=provider)
    max_retries = max(0, min(max_retries, 3))

    graph = StateGraph(AgentState)
    graph.add_node("generate_sql", lambda s: generate_sql_node(s, llm, target))
    graph.add_node("execute_sql", lambda s: execute_sql_node(s, target))
    graph.add_node("verify_and_summarize",
                   lambda s: verify_and_summarize_node(s, llm))
    graph.set_entry_point("generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_edge("execute_sql", "verify_and_summarize")
    graph.add_conditional_edges(
        "verify_and_summarize",
        should_continue,
        {"generate_sql": "generate_sql", END: END},
    )
    return graph.compile()


# Matches questions that clearly ask for a write/admin operation, used to
# short-circuit with a helpful message when writes are not enabled (the LLM
# otherwise tends to "smuggle" DDL inside a SELECT string literal).
_WRITE_INTENT = re.compile(
    r"\b("
    r"create\s+(?:\w+\s+){0,4}(?:table|index|view|database)"
    r"|insert\s+into"
    r"|update\s+[\w.\[\]]+\s+set"
    r"|delete\s+from"
    r"|drop\s+(?:\w+\s+){0,3}(?:table|index|view|database)"
    r"|alter\s+(?:\w+\s+){0,3}(?:table|index|view|database)"
    r"|truncate\s+(?:\w+\s+){0,3}(?:table|database)"
    r")\b",
    re.IGNORECASE,
)


def _looks_like_write_request(question: str) -> bool:
    return bool(_WRITE_INTENT.search(question))


def run_agent(
    question: str,
    *,
    db_path: str | Path | None = None,
    db_spec: str | Path | None = None,
    provider: str = "auto",
    max_retries: int = 3,
    allow_writes: bool = False,
    write_confirmed: bool = False,
    history: list[dict[str, Any]] | None = None,
    llm: LLMClient | None = None,
    previous_sql: str | None = None,
    repair_error: str | None = None,
) -> AgentState:
    """Convenience wrapper: build the graph and run one question.

    ``previous_sql``/``repair_error`` seed repair context so a failed
    statement (e.g. a rejected write) can be regenerated with the exact
    database error as feedback.
    """
    spec = db_spec if db_spec is not None else db_path
    target = resolve_target(spec)

    # Fast, friendly refusal for obvious write requests when the write path
    # is not enabled - avoids ~1min of LLM retries ending in a confusing
    # "multiple statements" error.
    if not (allow_writes and target.rw_allowed) \
            and _looks_like_write_request(question):
        return {
            "user_question": question,
            "db_spec": target.spec,
            "db_kind": target.kind,
            "db_location": target.location,
            "rw_allowed": target.rw_allowed,
            "allow_writes": allow_writes,
            "write_confirmed": write_confirmed,
            "retry_count": 0,
            "max_retries": max_retries,
            "attempt_history": [],
            "execution_status": "error",
            "security_violation": False,
            "healed": False,
            "pending_write": None,
            "verification": None,
            "result_summary": None,
            "error_message": (
                "This looks like a write/admin request, but writes are "
                "disabled for this run. Enable 'Allow writes on this "
                "database' in the sidebar (the target is also added to "
                "RW_ALLOWED_TARGETS) and ask again - the agent will show "
                "the exact SQL for your confirmation before executing."
            ),
            "conversation_history": list(history or []),
        }

    client = llm or LLMClient(primary=provider)
    agent = build_agent(spec, llm=client, max_retries=max_retries,
                        allow_writes=allow_writes)
    initial: AgentState = {
        "user_question": question,
        "db_spec": target.spec,
        "db_kind": target.kind,
        "db_location": target.location,
        "rw_allowed": target.rw_allowed,
        "allow_writes": allow_writes,
        "write_confirmed": write_confirmed,
        "retry_count": 0,
        "max_retries": max_retries,
        "attempt_history": [],
        "execution_status": "pending",
        "security_violation": False,
        "healed": False,
        "pending_write": None,
        "verification": None,
        "result_summary": None,
        "generated_sql": previous_sql,
        "error_message": repair_error,
        "conversation_history": list(history or []),
    }
    result: AgentState = agent.invoke(initial)
    return result


def confirm_pending_write(state: AgentState) -> dict[str, Any]:
    """Execute a previously parked write after explicit user confirmation.

    Re-resolves the target from the stored spec so the whitelist is checked
    again at execution time (defense against stale state).
    """
    pending = state.get("pending_write")
    if not pending:
        raise ValueError("No pending write to confirm.")
    target = resolve_target(state.get("db_spec"))
    if not target.rw_allowed:
        raise SecurityViolationError(
            "Target is not whitelisted for writes (RW_ALLOWED_TARGETS)."
        )
    pending_sql = pending["sql"]
    if len(split_sql_statements(pending_sql)) > 1:
        result = target.backend.execute_write_batch(pending_sql)
    else:
        result = target.backend.execute_write(pending_sql)
    history = [dict(h) for h in state.get("attempt_history", [])]
    if history:
        history[-1].update(row_count=result["row_count"], error=None)
    return {
        "query_results": result,
        "execution_status": "success",
        "pending_write": None,
        "attempt_history": history,
        "write_confirmed": True,
    }
