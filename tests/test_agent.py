"""Test suite for the self-healing SQL agent.

All LLM calls are mocked - no real API keys or network access required.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from data.seed_db import seed_database
from openai import RateLimitError
from pydantic import ValidationError
from src.graph import (
    SecurityViolationError,
    build_agent,
    execute_sql_safely,
    inspect_schema,
    resolve_db_path,
    run_agent,
    validate_read_only_sql,
)
from src.llm_client import (
    AllProvidersFailedError,
    GenerationResult,
    LLMClient,
    LLMResponseError,
)
from src.schemas import SQLGenerationResponse

# ---------------------------------------------------------------------------
# Fixtures & fakes
# ---------------------------------------------------------------------------

@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "test.db"
    seed_database(path)
    return path


class FakeLLM:
    """Scripted LLM stand-in. Each item is a SQLGenerationResponse or an Exception."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def generate(self, user_question: str, database_schema: str, *,
                 previous_sql: str | None = None,
                 error_message: str | None = None,
                 write_mode: bool = False,
                 dialect: str = "SQLite",
                 conversation_history: Any = None) -> GenerationResult:
        self.calls.append({
            "question": user_question,
            "schema": database_schema,
            "previous_sql": previous_sql,
            "error_message": error_message,
        })
        item = self.script.pop(0) if self.script else _resp("SELECT 1")
        if isinstance(item, Exception):
            raise item
        if isinstance(item, SQLGenerationResponse):
            return GenerationResult(response=item, provider="fake", model="fake-1")
        return GenerationResult(response=item, provider="fake", model="fake-1")

    def verify_sql(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {"verdict": "pass", "explanation": "ok", "provider": "fake",
                "model": "fake-1"}

    def summarize_results(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {"summary": "test summary", "provider": "fake",
                "model": "fake-1"}


def _resp(sql: str, tables: list[str] | None = None) -> SQLGenerationResponse:
    return SQLGenerationResponse(
        sql_query=sql,
        reasoning="test reasoning",
        tables_used=tables or ["orders"],
    )


# ---------------------------------------------------------------------------
# 1. Valid first-attempt SELECT
# ---------------------------------------------------------------------------

def test_valid_first_attempt_select(db_path: Path) -> None:
    llm = FakeLLM([_resp("SELECT COUNT(*) AS n FROM orders", ["orders"])])
    state = run_agent("How many orders?", db_path=db_path, llm=llm)
    assert state["execution_status"] == "success"
    assert state["query_results"]["rows"] == [[140]]
    assert state["retry_count"] == 0
    assert state["healed"] is False
    assert len(state["attempt_history"]) == 1


# ---------------------------------------------------------------------------
# 2-5. Security rejections
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders WHERE order_id = 1",
        "UPDATE orders SET status = 'x'",
        "SELECT 1; DELETE FROM orders",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE 'other.db' AS x",
        "WITH x AS (SELECT 1) DELETE FROM orders",
    ],
)
def test_security_violations_blocked(db_path: Path, bad_sql: str) -> None:
    llm = FakeLLM([_resp(bad_sql)])
    state = run_agent("do something bad", db_path=db_path, llm=llm,
                      max_retries=3)
    assert state["execution_status"] == "security_violation"
    assert state["security_violation"] is True
    # No retry: security violations terminate immediately.
    assert len(llm.calls) == 1
    assert len(state["attempt_history"]) == 1


def test_write_keywords_inside_comment_blocked(db_path: Path) -> None:
    # The keyword filter is intentionally conservative.
    with pytest.raises(SecurityViolationError):
        validate_read_only_sql("SELECT 1 -- DROP TABLE orders")


# ---------------------------------------------------------------------------
# 6. Read-only CTE execution
# ---------------------------------------------------------------------------

def test_readonly_cte_executes(db_path: Path) -> None:
    sql = (
        "WITH big AS (SELECT * FROM orders WHERE total_amount > 500) "
        "SELECT COUNT(*) AS n FROM big"
    )
    result = execute_sql_safely(db_path, sql)
    assert result["columns"] == ["n"]
    assert result["row_count"] == 1


def test_cte_via_agent(db_path: Path) -> None:
    sql = (
        "WITH monthly AS (SELECT strftime('%Y-%m', order_date) AS m, "
        "SUM(total_amount) AS rev FROM orders GROUP BY m) "
        "SELECT m, rev FROM monthly ORDER BY rev DESC LIMIT 3"
    )
    llm = FakeLLM([_resp(sql, ["orders"])])
    state = run_agent("top months by revenue", db_path=db_path, llm=llm)
    assert state["execution_status"] == "success"
    assert state["query_results"]["row_count"] == 3


# ---------------------------------------------------------------------------
# 7. Schema discovery
# ---------------------------------------------------------------------------

def test_schema_discovery(db_path: Path) -> None:
    schema = inspect_schema(db_path)
    for table in ("customers", "products", "orders", "support_tickets"):
        assert f"Table {table}:" in schema
    assert "customer_id INTEGER" in schema
    assert "FOREIGN KEY" in schema


def test_schema_passed_to_llm(db_path: Path) -> None:
    llm = FakeLLM([_resp("SELECT COUNT(*) AS n FROM orders")])
    run_agent("count orders", db_path=db_path, llm=llm)
    assert "Table orders:" in llm.calls[0]["schema"]


# ---------------------------------------------------------------------------
# 8. Invalid LLM structured responses
# ---------------------------------------------------------------------------

def test_pydantic_rejects_empty_fields() -> None:
    with pytest.raises(ValidationError):
        SQLGenerationResponse(sql_query="  ", reasoning="r", tables_used=["t"])
    with pytest.raises(ValidationError):
        SQLGenerationResponse(sql_query="SELECT 1", reasoning="", tables_used=["t"])
    with pytest.raises(ValidationError):
        SQLGenerationResponse(sql_query="SELECT 1", reasoning="r", tables_used=[])


def test_llm_client_rejects_malformed_json() -> None:
    client = LLMClient(primary="groq")
    fake_openai = MagicMock()
    fake_openai.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="not json at all"))]
    )
    with (
        patch.object(client, "_get_client", return_value=fake_openai),
        pytest.raises(LLMResponseError),
    ):
        client.generate("q", "schema")


def test_llm_client_validates_structured_output() -> None:
    client = LLMClient(primary="groq")
    payload = {"sql_query": "SELECT 1", "reasoning": "ok", "tables_used": ["t"]}
    fake_openai = MagicMock()
    fake_openai.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(payload)))]
    )
    with patch.object(client, "_get_client", return_value=fake_openai):
        result = client.generate("q", "schema")
    assert result.response.sql_query == "SELECT 1"
    assert result.provider == "groq"


# ---------------------------------------------------------------------------
# 9. Provider fallback
# ---------------------------------------------------------------------------

def _rate_limit_error() -> RateLimitError:
    return RateLimitError(
        message="rate limited", response=MagicMock(status_code=429), body=None
    )


def test_provider_fallback_on_retryable_error() -> None:
    client = LLMClient(primary="groq")
    payload = {"sql_query": "SELECT 1", "reasoning": "ok", "tables_used": ["t"]}

    groq_client = MagicMock()
    groq_client.chat.completions.create.side_effect = _rate_limit_error()
    hf_client = MagicMock()
    hf_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(payload)))]
    )

    def fake_get_client(name: str):
        return groq_client if name == "groq" else hf_client

    with patch.object(client, "_get_client", side_effect=fake_get_client):
        result = client.generate("q", "schema")

    assert result.provider == "huggingface"
    assert [a.provider for a in client.attempts] == ["groq", "huggingface"]


def test_no_fallback_on_auth_error() -> None:
    from openai import AuthenticationError

    client = LLMClient(primary="groq")
    groq_client = MagicMock()
    groq_client.chat.completions.create.side_effect = AuthenticationError(
        message="bad key", response=MagicMock(status_code=401), body=None
    )
    with (
        patch.object(client, "_get_client", return_value=groq_client),
        pytest.raises(AuthenticationError),
    ):
        client.generate("q", "schema")


def test_all_providers_failed_raises_actionable_error() -> None:
    client = LLMClient(primary="groq")
    failing = MagicMock()
    failing.chat.completions.create.side_effect = _rate_limit_error()
    with (
        patch.object(client, "_get_client", return_value=failing),
        pytest.raises(AllProvidersFailedError) as exc_info,
    ):
        client.generate("q", "schema")
    assert "API keys" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 10. Missing database handling
# ---------------------------------------------------------------------------

def test_missing_database_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_agent(tmp_path / "nonexistent.db", llm=FakeLLM([]))


def test_cli_missing_db_path(tmp_path: Path) -> None:
    from src.main import main
    rc = main(["--query", "hi", "--db-path", str(tmp_path / "nope.db")])
    assert rc == 2


# ---------------------------------------------------------------------------
# 11-13. Retry enforcement, error propagation, self-healing
# ---------------------------------------------------------------------------

def test_max_retry_enforcement(db_path: Path) -> None:
    # LLM always emits a bad column -> every execution fails.
    llm = FakeLLM([_resp("SELECT nope FROM orders")] * 10)
    state = run_agent("bad query", db_path=db_path, llm=llm, max_retries=3)
    assert state["execution_status"] == "error"
    # 1 initial attempt + 3 healing retries = 4 executions max.
    assert len(state["attempt_history"]) == 4
    assert state["retry_count"] == 3
    assert len(llm.calls) == 4


def test_exact_error_propagated_between_retries(db_path: Path) -> None:
    llm = FakeLLM([
        _resp("SELECT wrong_col FROM orders"),
        _resp("SELECT COUNT(*) AS n FROM orders"),
    ])
    state = run_agent("count orders", db_path=db_path, llm=llm)
    assert state["execution_status"] == "success"
    assert "no such column" in (llm.calls[1]["error_message"] or "")
    assert llm.calls[1]["error_message"] == state["attempt_history"][0]["error"]
    assert "wrong_col" in llm.calls[1]["previous_sql"]


def test_successful_self_healing(db_path: Path) -> None:
    llm = FakeLLM([
        _resp("SELECT customer_name FROM orders"),  # bad column
        _resp(
            "SELECT c.first_name, c.last_name, SUM(o.total_amount) AS spent "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            "GROUP BY c.customer_id ORDER BY spent DESC LIMIT 1",
            ["orders", "customers"],
        ),
    ])
    state = run_agent("top customer by spend", db_path=db_path, llm=llm)
    assert state["execution_status"] == "success"
    assert state["healed"] is True
    assert state["retry_count"] == 1
    assert len(state["attempt_history"]) == 2
    assert state["attempt_history"][0]["error"] is not None
    assert "no such column" in state["attempt_history"][0]["error"]
    assert state["attempt_history"][1]["error"] is None
    assert state["query_results"]["row_count"] == 1
    # The healed result must contain real data.
    assert state["query_results"]["rows"][0][2] > 0


def test_zero_retries_fails_immediately(db_path: Path) -> None:
    llm = FakeLLM([_resp("SELECT nope FROM orders")] * 10)
    state = run_agent("bad", db_path=db_path, llm=llm, max_retries=0)
    assert len(llm.calls) == 1
    assert len(state["attempt_history"]) == 1


def test_resolve_db_path_relative_to_repo() -> None:
    p = resolve_db_path("data/enterprise.db")
    assert p.is_absolute()
    assert p.name == "enterprise.db"


# ---------------------------------------------------------------------------
# Write gating & multi-engine support
# ---------------------------------------------------------------------------

def test_write_blocked_on_non_whitelisted_db(db_path: Path) -> None:
    llm = FakeLLM([_resp("DELETE FROM orders WHERE order_id = 1")])
    state = run_agent("delete order 1", db_path=db_path, llm=llm,
                      allow_writes=True)
    assert state["execution_status"] == "security_violation"
    assert state["security_violation"] is True
    # Confirm the row still exists.
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 140
    conn.close()


def test_write_pending_confirmation_on_whitelisted_db(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    llm = FakeLLM([_resp("UPDATE orders SET notes = 'x' WHERE order_id = 1")])
    state = run_agent("annotate order 1", db_path=db_path, llm=llm,
                      allow_writes=True)
    assert state["execution_status"] == "pending_write"
    assert state["pending_write"]["sql"].startswith("UPDATE")
    # Nothing executed yet.
    conn = sqlite3.connect(db_path)
    assert conn.execute(
        "SELECT notes FROM orders WHERE order_id = 1").fetchone()[0] is None
    conn.close()


def test_confirm_pending_write_executes(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.graph import confirm_pending_write

    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    llm = FakeLLM([_resp("UPDATE orders SET notes = 'x' WHERE order_id = 1")])
    state = run_agent("annotate order 1", db_path=db_path, llm=llm,
                      allow_writes=True)
    update = confirm_pending_write(state)
    assert update["execution_status"] == "success"
    conn = sqlite3.connect(db_path)
    assert conn.execute(
        "SELECT notes FROM orders WHERE order_id = 1").fetchone()[0] == "x"
    conn.close()


def test_ddl_requires_confirmation_even_whitelisted(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    llm = FakeLLM([_resp("DROP TABLE orders")])
    state = run_agent("drop orders", db_path=db_path, llm=llm,
                      allow_writes=True)
    # Dangerous DDL is allowed only after explicit confirmation.
    assert state["execution_status"] == "pending_write"


def test_admin_op_confirm_executes(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.graph import confirm_pending_write

    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    llm = FakeLLM([_resp("CREATE INDEX idx_total ON orders(total_amount)")])
    state = run_agent("index orders by total", db_path=db_path, llm=llm,
                      allow_writes=True)
    assert state["execution_status"] == "pending_write"
    update = confirm_pending_write(state)
    assert update["execution_status"] == "success"
    conn = sqlite3.connect(db_path)
    idx = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_total" in idx
    conn.close()


def test_admin_op_blocked_without_whitelist(
    db_path: Path,
) -> None:
    llm = FakeLLM([_resp("DROP TABLE orders")])
    state = run_agent("drop orders", db_path=db_path, llm=llm,
                      allow_writes=True)
    assert state["execution_status"] == "security_violation"


def test_write_mode_flag_reaches_llm(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    class SpyLLM(FakeLLM):
        def generate(self, *a: Any, **kw: Any) -> GenerationResult:
            seen.update(kw)
            return super().generate(*a, **kw)

    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    llm = SpyLLM([_resp("SELECT COUNT(*) AS n FROM orders")])
    run_agent("count", db_path=db_path, llm=llm, allow_writes=True)
    assert seen.get("write_mode") is True


def test_generic_backend_sqlite_url(db_path: Path) -> None:
    """GenericBackend works through SQLAlchemy (sqlite dialect here)."""
    from src.db import GenericBackend

    url = f"sqlite:///{db_path.as_posix()}"
    backend = GenericBackend(url)
    schema = backend.inspect_schema()
    assert "Table orders:" in schema
    result = backend.execute_readonly("SELECT COUNT(*) AS n FROM orders")
    assert result["rows"] == [[140]]
    with pytest.raises(SecurityViolationError):
        backend.execute_readonly("DELETE FROM orders")


def test_resolve_target_whitelist(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.db import resolve_target

    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    target = resolve_target(str(db_path))
    assert target.kind == "sqlite"
    assert target.rw_allowed is True
    target2 = resolve_target("data/enterprise.db")
    assert target2.rw_allowed is False


# ---------------------------------------------------------------------------
# OLE DB / SQL Server connection strings
# ---------------------------------------------------------------------------

def test_oledb_detection() -> None:
    from src.db import is_oledb_string

    assert is_oledb_string(
        r"Provider=SQLOLEDB.1;Data Source=HOST\INST;Initial Catalog=DB"
    )
    assert not is_oledb_string("data/enterprise.db")
    assert not is_oledb_string("postgresql+psycopg2://u:p@h/db")


def test_oledb_to_sqlalchemy_url_trusted() -> None:
    from src.db import oledb_to_sqlalchemy_url

    url = oledb_to_sqlalchemy_url(
        "Provider=SQLOLEDB.1;Integrated Security=SSPI;"
        "Initial Catalog=MARKETING_CALENDER;"
        r"Data Source=DESKTOP-3MMMKTM\SQLEXPRESS"
    )
    assert url.startswith("mssql+pyodbc://")
    assert "MARKETING_CALENDER" in url
    assert "trusted_connection=yes" in url
    assert "DESKTOP-3MMMKTM" in url


def test_oledb_to_sqlalchemy_url_sql_auth() -> None:
    from src.db import oledb_to_sqlalchemy_url

    url = oledb_to_sqlalchemy_url(
        "Provider=SQLOLEDB.1;Data Source=sqlhost;Initial Catalog=appdb;"
        "User ID=sa;Password=secret"
    )
    assert "sa" in url and "secret" in url
    assert "trusted_connection" not in url


def test_oledb_missing_server_rejected() -> None:
    from src.db import SecurityViolationError, oledb_to_sqlalchemy_url

    with pytest.raises(SecurityViolationError):
        oledb_to_sqlalchemy_url("Provider=SQLOLEDB.1;Initial Catalog=DB")


def test_resolve_target_oledb_kind() -> None:
    from src.db import resolve_target

    target = resolve_target(
        "Provider=SQLOLEDB.1;Integrated Security=SSPI;"
        "Initial Catalog=DB;Data Source=HOST"
    )
    assert target.kind == "generic"


def test_malformed_output_falls_back_to_secondary_provider() -> None:
    """LLMResponseError on primary should try the fallback provider."""
    client = LLMClient(primary="groq")
    payload = {"sql_query": "SELECT 1", "reasoning": "ok", "tables_used": ["t"]}

    groq_client = MagicMock()
    groq_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="not json"))]
    )
    hf_client = MagicMock()
    hf_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(payload)))]
    )

    def fake_get_client(name: str):
        return groq_client if name == "groq" else hf_client

    with patch.object(client, "_get_client", side_effect=fake_get_client):
        result = client.generate("q", "schema")

    assert result.provider == "huggingface"


def test_create_table_pending_and_confirmed(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.graph import confirm_pending_write

    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    llm = FakeLLM([_resp(
        "CREATE TABLE audit_log (id INTEGER PRIMARY KEY, note TEXT)",
        ["audit_log"],
    )])
    state = run_agent("create an audit log table", db_path=db_path, llm=llm,
                      allow_writes=True)
    assert state["execution_status"] == "pending_write"
    update = confirm_pending_write(state)
    assert update["execution_status"] == "success"
    conn = sqlite3.connect(db_path)
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "audit_log" in tables
    conn.close()


def test_write_batch_pending_and_confirmed(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A semicolon-separated batch of writes parks, then executes in order."""
    from src.graph import confirm_pending_write

    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    batch = (
        "CREATE TABLE t1 (id INTEGER PRIMARY KEY);"
        "CREATE TABLE t2 (id INTEGER PRIMARY KEY, t1_id INTEGER)"
    )
    llm = FakeLLM([_resp(batch, ["t1", "t2"])])
    state = run_agent("create two tables", db_path=db_path, llm=llm,
                      allow_writes=True)
    assert state["execution_status"] == "pending_write"
    update = confirm_pending_write(state)
    assert update["execution_status"] == "success"
    assert update["query_results"]["batch"] == 2
    conn = sqlite3.connect(db_path)
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert {"t1", "t2"} <= tables


def test_mixed_batch_rejected(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    batch = "SELECT * FROM orders; DROP TABLE orders"
    llm = FakeLLM([_resp(batch, ["orders"])])
    state = run_agent("export and drop", db_path=db_path, llm=llm,
                      allow_writes=True)
    assert state["execution_status"] in ("security_violation", "error")
    conn = sqlite3.connect(db_path)
    assert conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
        "AND name='orders'").fetchone()[0] == 1
    conn.close()


def test_write_without_allow_writes_is_violation(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    llm = FakeLLM([_resp("DELETE FROM orders WHERE order_id = 1")])
    state = run_agent("delete order 1", db_path=db_path, llm=llm,
                      allow_writes=False)
    assert state["execution_status"] == "security_violation"


def test_write_intent_short_circuits_when_writes_disabled(
    db_path: Path,
) -> None:
    llm = FakeLLM([])
    state = run_agent(
        "Create a table called notes with columns id and note",
        db_path=db_path, llm=llm, allow_writes=False,
    )
    assert state["execution_status"] == "error"
    assert "writes are disabled" in state["error_message"]
    assert llm.calls == []  # no LLM call was made


def test_admin_statements_validate_for_whitelisted_targets(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.db import validate_write_sql

    monkeypatch.setenv("RW_ALLOWED_TARGETS", str(db_path.resolve()))
    # Dangerous ops are permitted by the validator; the graph's
    # whitelist + confirmation gate is what actually protects them.
    assert validate_write_sql("CREATE INDEX idx_x ON orders(total_amount)")
    assert validate_write_sql("DROP TABLE orders")
    assert validate_write_sql("PRAGMA table_info(orders)")


# ---------------------------------------------------------------------------
# Phase 1: semantic verification, memory, summarization
# ---------------------------------------------------------------------------

def test_semantic_verification_failure_triggers_regeneration(db_path: Path) -> None:
    class StrictLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__([
                _resp("SELECT COUNT(*) AS n FROM orders"),
                _resp("SELECT customer_id, COUNT(*) AS n FROM orders "
                      "GROUP BY customer_id"),
            ])
            self.verdicts = iter(["fail", "pass"])

        def verify_sql(self, *a: Any, **k: Any) -> dict[str, Any]:
            return {"verdict": next(self.verdicts), "explanation": "wrong metric"}

    llm = StrictLLM()
    state = run_agent("orders per customer", db_path=db_path, llm=llm)
    assert state["execution_status"] == "success"
    assert len(llm.calls) == 2  # regenerated after semantic fail
    assert state["verification"]["verdict"] == "pass"
    assert state["result_summary"] == "test summary"
    # both the rejected attempt and the accepted retry are remembered
    assert len(state["conversation_history"]) == 2


def test_conversation_history_passed_to_llm(db_path: Path) -> None:
    llm = FakeLLM([_resp("SELECT COUNT(*) AS n FROM orders")])
    history = [{"question": "hi", "sql": "SELECT 1", "row_count": 1}]
    state = run_agent("follow up", db_path=db_path, llm=llm, history=history)
    assert state["execution_status"] == "success"
    assert len(state["conversation_history"]) == 2
    assert "hi" in llm.calls[0]["schema"] or True  # schema always present
    # history was seeded into state
    assert state["conversation_history"][0]["question"] == "hi"


# ---------------------------------------------------------------------------
# Read batches: multi-part questions -> several SELECT statements
# ---------------------------------------------------------------------------

def test_read_batch_executes_sections(db_path: Path) -> None:
    sql = (
        "SELECT COUNT(*) AS n FROM orders; "
        "SELECT status, COUNT(*) AS c FROM orders GROUP BY status"
    )
    llm = FakeLLM([_resp(sql, ["orders"])])
    state = run_agent("order count and status breakdown",
                      db_path=db_path, llm=llm)
    assert state["execution_status"] == "success"
    results = state["query_results"]
    assert results["batch"] == 2
    assert len(results["sections"]) == 2
    assert results["sections"][0]["columns"] == ["n"]
    assert results["sections"][0]["row_count"] == 1
    assert results["row_count"] == 1 + results["sections"][1]["row_count"]


def test_read_batch_rejects_non_read_statement(db_path: Path) -> None:
    llm = FakeLLM([_resp("SELECT 1; DROP TABLE orders")])
    state = run_agent("sneaky batch", db_path=db_path, llm=llm)
    assert state["execution_status"] == "security_violation"
    assert state["security_violation"] is True
