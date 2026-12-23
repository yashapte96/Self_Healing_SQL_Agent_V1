"""Pydantic models shared across the agent: LLM output and graph state."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator


class SQLGenerationResponse(BaseModel):
    """Structured output expected from the LLM for a single generation attempt."""

    sql_query: str = Field(..., description="A single read-only SQLite SELECT statement")
    reasoning: str = Field(..., description="Why this query answers the user's question")
    tables_used: list[str] = Field(..., description="Tables referenced by the query")

    @field_validator("sql_query")
    @classmethod
    def _sql_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("sql_query must not be empty")
        return v.strip().rstrip(";")

    @field_validator("reasoning")
    @classmethod
    def _reasoning_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("reasoning must not be empty")
        return v.strip()

    @field_validator("tables_used")
    @classmethod
    def _tables_not_blank(cls, v: list[str]) -> list[str]:
        cleaned = [t.strip() for t in v if t and t.strip()]
        if not cleaned:
            raise ValueError("tables_used must contain at least one table name")
        return cleaned


class AttemptRecord(TypedDict, total=False):
    """Serializable record of one generate/execute attempt."""

    attempt: int
    provider: str
    model: str
    sql: str
    reasoning: str
    error: str | None
    row_count: int | None


class AgentState(TypedDict, total=False):
    """LangGraph state for the self-healing SQL agent."""

    user_question: str
    database_schema: str
    db_path: str
    db_spec: str
    db_kind: str
    db_location: str
    rw_allowed: bool
    allow_writes: bool
    write_confirmed: bool
    pending_write: dict[str, Any] | None
    generated_sql: str
    reasoning: str
    tables_used: list[str]
    error_message: str | None
    retry_count: int
    query_results: dict[str, Any] | None
    execution_status: Literal[
        "pending", "success", "error", "security_violation", "failed",
        "pending_write",
    ]
    provider_used: str | None
    model_used: str | None
    attempt_history: list[AttemptRecord]
    max_retries: int
    healed: bool
    security_violation: bool
    verification: dict[str, Any] | None
    result_summary: str | None
    conversation_history: list[dict[str, Any]]
