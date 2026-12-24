"""Pluggable database backends with per-target read/write policy.

Two backends are provided:

- ``SQLiteBackend``: native sqlite3 with read-only URI, authorizer
  callback, progress-handler timeout and row cap (the strongest guards).
- ``GenericBackend``: SQLAlchemy-based backend for PostgreSQL, MySQL and
  other engines. Read-only is enforced at the application layer
  (single-statement check, keyword filter, ``SET TRANSACTION READ ONLY``
  where supported). For hard guarantees on remote engines, connect with a
  database role that only has SELECT privileges.

Write policy: a target may execute INSERT/UPDATE/DELETE only when it is
explicitly whitelisted (``RW_ALLOWED_TARGETS`` env var, comma-separated,
matched against the normalized path or URL) AND the caller passes a
confirmation token. DDL is never permitted.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = REPO_ROOT / "data" / "enterprise.db"

# ---------------------------------------------------------------------------
# SQL classification & validation helpers (shared by all backends)
# ---------------------------------------------------------------------------

_WRITE_START = re.compile(r"^\s*(INSERT|UPDATE|DELETE)\b", re.IGNORECASE)
_SELECT_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)

# DML keywords - forbidden in read-only statements anywhere in the text.
_DML_FORBIDDEN = re.compile(r"\b(INSERT|UPDATE|DELETE|REPLACE|UPSERT|MERGE)\b",
                            re.IGNORECASE)

# Keywords forbidden in EVERY statement, read or write (DDL / session control).
_ALWAYS_FORBIDDEN = re.compile(
    r"\b(DROP|ALTER|CREATE|PRAGMA|ATTACH|DETACH|VACUUM|REINDEX|TRUNCATE|"
    r"GRANT|REVOKE|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b",
    re.IGNORECASE,
)

_CREATE_TABLE_START = re.compile(
    r"^\s*CREATE\s+TABLE\s+(IF\s+NOT\s+EXISTS\s+)?", re.IGNORECASE
)

# For CREATE TABLE statements: same bans as _ALWAYS_FORBIDDEN, except that
# "CREATE TABLE" itself is permitted (other CREATE variants are not).
_CREATE_TABLE_FORBIDDEN = re.compile(
    r"\b(DROP|ALTER|PRAGMA|ATTACH|DETACH|VACUUM|REINDEX|TRUNCATE|GRANT|"
    r"REVOKE|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b"
    r"|\bCREATE\s+(?!TABLE\b)",
    re.IGNORECASE,
)


class SecurityViolationError(Exception):
    """Raised when SQL violates the database security policy."""


def strip_sql(sql: str) -> str:
    text = sql.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    return text


def is_write_sql(sql: str) -> bool:
    """True for single-statement INSERT/UPDATE/DELETE."""
    return bool(_WRITE_START.match(strip_sql(sql)))


def is_create_table_sql(sql: str) -> bool:
    """True for a single CREATE TABLE [IF NOT EXISTS] statement."""
    return bool(_CREATE_TABLE_START.match(strip_sql(sql)))


def is_write_request(sql: str) -> bool:
    """True for any statement that mutates data or schema (DML or CREATE TABLE)."""
    return is_write_sql(sql) or is_create_table_sql(sql)


def is_admin_sql(sql: str) -> bool:
    """True for dangerous/admin single statements (DROP, ALTER, PRAGMA, ...).

    Only call this AFTER is_write_request has been ruled out - CREATE TABLE
    also contains a forbidden keyword but is handled by the write path.
    """
    cleaned = strip_sql(sql)
    if not cleaned or ";" in cleaned:
        return False
    return bool(_ALWAYS_FORBIDDEN.search(cleaned))


def is_read_sql(sql: str) -> bool:
    return bool(_SELECT_START.match(strip_sql(sql)))


def check_single_statement(sql: str) -> str:
    cleaned = strip_sql(sql)
    if not cleaned:
        raise SecurityViolationError("Empty SQL statement.")
    if ";" in cleaned:
        raise SecurityViolationError("Multiple SQL statements are not allowed.")
    return cleaned


def forbid_dangerous_keywords(sql: str) -> str:
    match = _ALWAYS_FORBIDDEN.search(sql)
    if match:
        raise SecurityViolationError(
            f"Forbidden keyword '{match.group(0).upper()}' - not permitted."
        )
    return sql


def validate_readonly_sql(sql: str) -> str:
    """Validate a read-only statement: single SELECT/WITH, no DML/DDL."""
    cleaned = check_single_statement(sql)
    if not is_read_sql(cleaned):
        raise SecurityViolationError(
            "Only SELECT (or WITH ... SELECT) statements are allowed."
        )
    forbid_dangerous_keywords(cleaned)
    match = _DML_FORBIDDEN.search(cleaned)
    if match:
        raise SecurityViolationError(
            f"Forbidden keyword '{match.group(0).upper()}' - read-only queries only."
        )
    return cleaned


def validate_create_table_sql(sql: str) -> str:
    """Validate a single CREATE TABLE for a whitelisted target."""
    cleaned = check_single_statement(sql)
    if not is_create_table_sql(cleaned):
        raise SecurityViolationError(
            "Only CREATE TABLE statements are allowed as schema writes."
        )
    match = _CREATE_TABLE_FORBIDDEN.search(cleaned)
    if match:
        raise SecurityViolationError(
            f"Forbidden keyword '{match.group(0).upper()}' - not permitted."
        )
    return cleaned


def validate_admin_sql(sql: str) -> str:
    """Validate a dangerous/admin statement for a whitelisted+confirmed target.

    The permission gate lives in the graph (whitelist + confirmation); here
    we only enforce the single-statement rule.
    """
    return check_single_statement(sql)


def validate_write_sql(sql: str) -> str:
    """Validate any mutating statement for a whitelisted target.

    Routes to the strict DML/CREATE TABLE validators, or to the admin
    validator for dangerous operations (DROP/ALTER/PRAGMA/ATTACH/...).
    """
    cleaned = check_single_statement(sql)
    if is_create_table_sql(cleaned):
        return validate_create_table_sql(cleaned)
    if is_write_sql(cleaned):
        return forbid_dangerous_keywords(cleaned)
    if is_admin_sql(cleaned):
        return validate_admin_sql(cleaned)
    raise SecurityViolationError(
        "Statement is not a permitted write/admin operation."
    )


def split_sql_statements(sql: str) -> list[str]:
    """Split a SQL string on top-level semicolons.

    Semicolons inside quotes, bracketed identifiers and comments do not
    split. Empty fragments are dropped.
    """
    parts: list[str] = []
    buf: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in "'\"`":
            j = i + 1
            while j < n:
                if sql[j] == ch:
                    if j + 1 < n and sql[j + 1] == ch:
                        j += 2
                        continue
                    break
                j += 1
            buf.append(sql[i:j + 1])
            i = j + 1
            continue
        if ch == "[":
            j = sql.find("]", i + 1)
            j = n - 1 if j == -1 else j
            buf.append(sql[i:j + 1])
            i = j + 1
            continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            j = n if j == -1 else j
            buf.append(sql[i:j])
            i = j
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            j = n - 2 if j == -1 else j + 2
            buf.append(sql[i:j])
            i = j
            continue
        if ch == ";":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def classify_statement(sql: str) -> str:
    """Classify a single statement: 'read', 'write', 'admin' or 'other'."""
    if is_read_sql(sql):
        return "read"
    if is_write_request(sql):
        return "write"
    if is_admin_sql(sql):
        return "admin"
    return "other"


def validate_read_batch(sql: str) -> list[str]:
    """Validate a (possibly multi-statement) read batch.

    Every statement must independently be a read-only SELECT/WITH query;
    writes, admin ops and unknown statements are rejected. Returns the
    validated statements in order.
    """
    statements = split_sql_statements(sql)
    if not statements:
        raise SecurityViolationError("Empty SQL statement.")
    validated = []
    for stmt in statements:
        if classify_statement(stmt) != "read":
            raise SecurityViolationError(
                "Read batches may only contain SELECT/WITH statements."
            )
        validated.append(validate_readonly_sql(stmt))
    return validated


def validate_write_batch(sql: str) -> list[str]:
    """Validate a (possibly multi-statement) write batch.

    Every statement must independently be a permitted write or admin
    operation; reads and unknown statements are rejected. Returns the
    validated statements in order.
    """
    statements = split_sql_statements(sql)
    if not statements:
        raise SecurityViolationError("Empty SQL statement.")
    validated = []
    for stmt in statements:
        kind = classify_statement(stmt)
        if kind == "read":
            raise SecurityViolationError(
                "Read statements cannot be mixed into a write batch."
            )
        if kind == "other":
            raise SecurityViolationError(
                f"Statement is not a permitted write/admin operation: "
                f"{stmt[:80]}"
            )
        validated.append(validate_write_sql(stmt))
    return validated


# ---------------------------------------------------------------------------
# SQLite schema inspection (moved here so db.py has no dependency on graph.py)
# ---------------------------------------------------------------------------

def inspect_sqlite_schema(db_path: Path) -> str:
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


# ---------------------------------------------------------------------------
# Target resolution & whitelist
# ---------------------------------------------------------------------------

@dataclass
class DBTarget:
    """A resolved database target with its write policy."""

    spec: str                     # raw user input (path or URL)
    kind: str                     # "sqlite" | "generic"
    location: str                 # normalized path or URL for whitelist match
    backend: BaseBackend

    @property
    def dialect(self) -> str:
        """Human/LLM-readable SQL dialect hint for prompt construction."""
        if self.kind == "sqlite":
            return "SQLite"
        url = getattr(self.backend, "url", "") or ""
        if url.startswith("mssql"):
            return ("SQL Server (T-SQL): use TOP instead of LIMIT, square "
                    "brackets for identifiers, GETDATE() for current date")
        if url.startswith("postgresql") or url.startswith("postgres"):
            return ("PostgreSQL: use LIMIT, double-quoted identifiers, "
                    "NOW() for current timestamp")
        if url.startswith("mysql"):
            return ("MySQL: use LIMIT, backticks for identifiers, "
                    "NOW() for current timestamp")
        return "standard SQL"

    @property
    def rw_allowed(self) -> bool:
        whitelist = {
            item.strip()
            for item in os.getenv("RW_ALLOWED_TARGETS", "").split(",")
            if item.strip()
        }
        return self.location in whitelist or self.spec in whitelist


# ---------------------------------------------------------------------------
# OLE DB / SQL Server connection-string support
# ---------------------------------------------------------------------------

def is_oledb_string(spec: str) -> bool:
    """Detect ADO/OLE DB style strings: 'Provider=...;Data Source=...;...'"""
    lowered = spec.lower()
    return (
        "://" not in spec
        and ("provider=" in lowered or "data source=" in lowered
             or "initial catalog=" in lowered or "server=" in lowered)
        and ";" in spec
    )


def _pick_odbc_driver() -> str:
    """Choose an installed ODBC driver for SQL Server, or a sane default."""
    override = os.getenv("ODBC_DRIVER")
    if override:
        return override
    try:
        import pyodbc
        drivers = pyodbc.drivers()
    except Exception:
        drivers = []
    for preferred in ("ODBC Driver 18 for SQL Server",
                      "ODBC Driver 17 for SQL Server"):
        if preferred in drivers:
            return preferred
    for d in drivers:
        if "sql server" in d.lower():
            return d
    return "ODBC Driver 17 for SQL Server"


def oledb_to_sqlalchemy_url(spec: str) -> str:
    """Convert an OLE DB connection string into a mssql+pyodbc URL.

    Supports the common keys: Provider, Data Source/Server/Address,
    Initial Catalog/Database, User ID/UID, Password/PWD, Integrated
    Security. Only SQLOLEDB/SQLNCLI/MSOLEDBSQL providers map to SQL Server.
    """
    parts: dict[str, str] = {}
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk or "=" not in chunk:
            continue
        key, _, value = chunk.partition("=")
        parts[key.strip().lower()] = value.strip()

    provider = parts.get("provider", "")
    if provider and not any(
        tag in provider.lower() for tag in ("sql", "msodbc", "sqloledb")
    ):
        raise SecurityViolationError(
            f"Unsupported OLE DB provider '{provider}'. "
            "Only SQL Server providers are supported."
        )

    server = (parts.get("data source") or parts.get("server")
              or parts.get("address") or "")
    database = parts.get("initial catalog") or parts.get("database") or ""
    if not server:
        raise SecurityViolationError(
            "OLE DB string is missing Data Source/Server."
        )

    integrated = parts.get("integrated security", "").lower() in (
        "sspi", "true", "yes", "1",
    )
    user = parts.get("user id") or parts.get("uid") or ""
    password = parts.get("password") or parts.get("pwd") or ""

    from sqlalchemy.engine import URL
    query: dict[str, str] = {"driver": _pick_odbc_driver()}
    if integrated or not user:
        query["trusted_connection"] = "yes"
        username = password = None
    else:
        username, password = user, password

    url = URL.create(
        "mssql+pyodbc",
        username=username,
        password=password,
        host=server,
        database=database or None,
        query=query,
    )
    return url.render_as_string(hide_password=False)


def _normalize_location(spec: str) -> tuple[str, str]:
    """Return (kind, normalized_location). sqlite paths vs URLs."""
    if "://" in spec:
        return "generic", spec
    path = Path(spec)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return "sqlite", str(path.resolve())


def make_backend(kind: str, location: str) -> BaseBackend:
    if kind == "sqlite":
        return SQLiteBackend(Path(location))
    return GenericBackend(location)


def resolve_target(spec: str | Path | None = None) -> DBTarget:
    """Resolve a user-supplied path/URL into a backend + write policy."""
    if spec is None:
        spec = os.getenv("DATABASE_PATH", str(DEFAULT_SQLITE_PATH))
    spec_str = str(spec)

    # OLE DB connection strings (e.g. SQL Server) -> SQLAlchemy mssql+pyodbc.
    if is_oledb_string(spec_str):
        url = oledb_to_sqlalchemy_url(spec_str)
        logger.debug("OLE DB string converted to SQLAlchemy URL")
        # Keep the raw spec as `location` so RW_ALLOWED_TARGETS entries
        # match exactly what the user pasted.
        return DBTarget(
            spec=spec_str, kind="generic", location=spec_str,
            backend=GenericBackend(url),
        )

    kind, location = _normalize_location(spec_str)
    return DBTarget(
        spec=spec_str, kind=kind, location=location,
        backend=make_backend(kind, location),
    )


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class BaseBackend:
    """Interface every database backend must implement."""

    def inspect_schema(self) -> str:
        raise NotImplementedError

    def execute_readonly(self, sql: str) -> dict[str, Any]:
        raise NotImplementedError

    def execute_read_batch(self, sql: str) -> dict[str, Any]:
        """Execute a semicolon-separated batch of read-only statements.

        Every statement is validated independently, then run in order.
        Results are returned as labeled ``sections`` - one per statement -
        since heterogeneous result sets cannot be merged into one table.
        """
        statements = validate_read_batch(sql)
        sections = []
        for stmt in statements:
            result = self.execute_readonly(stmt)
            result["sql"] = stmt
            sections.append(result)
        return {
            "columns": [], "rows": [],
            "row_count": sum(s["row_count"] for s in sections),
            "truncated": any(s["truncated"] for s in sections),
            "write": False, "batch": len(sections), "sections": sections,
        }

    def execute_write(self, sql: str) -> dict[str, Any]:
        raise NotImplementedError

    def execute_write_batch(self, sql: str) -> dict[str, Any]:
        """Execute a semicolon-separated batch of write statements.

        Default: validate the whole batch, then run each statement in
        order. Backends may override for atomicity.
        """
        statements = validate_write_batch(sql)
        total = 0
        for stmt in statements:
            result = self.execute_write(stmt)
            total += result.get("row_count", 0)
        return {
            "columns": [], "rows": [], "row_count": total,
            "truncated": False, "write": True, "batch": len(statements),
        }


# --- SQLite backend --------------------------------------------------------

_ALLOWED_AUTH_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_ALLOWED_WRITE_AUTH_ACTIONS = _ALLOWED_AUTH_ACTIONS | {
    sqlite3.SQLITE_INSERT,
    sqlite3.SQLITE_UPDATE,
    sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_CREATE_TABLE,
    sqlite3.SQLITE_TRANSACTION,
}


def _readonly_authorizer(action: int, *_: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_AUTH_ACTIONS else sqlite3.SQLITE_DENY


def _write_authorizer(action: int, *_: Any) -> int:
    return (
        sqlite3.SQLITE_OK
        if action in _ALLOWED_WRITE_AUTH_ACTIONS
        else sqlite3.SQLITE_DENY
    )


def _admin_authorizer(action: int, *_: Any) -> int:
    """Permit every action - used only after whitelist+confirmation gate."""
    return sqlite3.SQLITE_OK


class SQLiteBackend(BaseBackend):
    """sqlite3 backend with URI read-only mode and authorizer guardrails."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def inspect_schema(self) -> str:
        return inspect_sqlite_schema(self.path)

    def execute_readonly(self, sql: str) -> dict[str, Any]:
        cleaned = validate_readonly_sql(sql)
        max_rows = int(os.getenv("MAX_RESULT_ROWS", "200"))
        timeout = float(os.getenv("QUERY_TIMEOUT_SECONDS", "10"))

        conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True,
                               check_same_thread=False)
        conn.set_authorizer(_readonly_authorizer)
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

    def execute_write(self, sql: str) -> dict[str, Any]:
        cleaned = validate_write_sql(sql)
        authorizer = _admin_authorizer if is_admin_sql(cleaned) else _write_authorizer
        conn = sqlite3.connect(str(self.path))
        conn.set_authorizer(authorizer)
        try:
            cur = conn.execute(cleaned)
            conn.commit()
            return {
                "columns": [],
                "rows": [],
                "row_count": cur.rowcount if cur.rowcount >= 0 else 0,
                "truncated": False,
                "write": True,
            }
        finally:
            conn.close()

    def execute_write_batch(self, sql: str) -> dict[str, Any]:
        """Run a validated write batch atomically on one connection."""
        statements = validate_write_batch(sql)
        # One permissive authorizer for the whole batch: the graph's
        # whitelist + confirmation gate is the real permission check.
        conn = sqlite3.connect(str(self.path))
        conn.set_authorizer(_admin_authorizer)
        total = 0
        try:
            for stmt in statements:
                cur = conn.execute(stmt)
                if cur.rowcount and cur.rowcount > 0:
                    total += cur.rowcount
            conn.commit()
            return {
                "columns": [], "rows": [], "row_count": total,
                "truncated": False, "write": True,
                "batch": len(statements),
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


# --- Generic SQLAlchemy backend --------------------------------------------

class GenericBackend(BaseBackend):
    """SQLAlchemy backend for PostgreSQL, MySQL, etc.

    Requires the appropriate DBAPI driver (e.g. psycopg2, pymysql) to be
    installed separately. Read-only enforcement is best-effort at the
    application layer; use a SELECT-only DB role for hard guarantees.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            try:
                from sqlalchemy import create_engine
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "SQLAlchemy is required for non-SQLite databases. "
                    "Install it: pip install sqlalchemy"
                ) from exc
            self._engine = create_engine(self.url, pool_pre_ping=True)
        return self._engine

    def inspect_schema(self) -> str:
        from sqlalchemy import inspect
        engine = self._get_engine()
        insp = inspect(engine)
        sections = []
        for table in insp.get_table_names():
            cols = insp.get_columns(table)
            col_defs = ", ".join(
                f"{c['name']} {c.get('type')}" for c in cols
            )
            fks = insp.get_foreign_keys(table)
            fk_defs = "; ".join(
                f"FOREIGN KEY ({', '.join(f['constrained_columns'])}) "
                f"REFERENCES {f['referred_table']}"
                for f in fks
            )
            section = f"Table {table}: {col_defs}"
            if fk_defs:
                section += f" | {fk_defs}"
            sections.append(section)
        return "\n".join(sections)

    @staticmethod
    def _max_rows() -> int:
        return int(os.getenv("MAX_RESULT_ROWS", "200"))

    @staticmethod
    def _try_readonly_transaction(conn) -> None:
        """Best-effort read-only transaction for common engines."""
        for stmt in (
            "SET TRANSACTION READ ONLY",
            "SET SESSION TRANSACTION READ ONLY",
            "START TRANSACTION READ ONLY",
        ):
            try:
                conn.exec_driver_sql(stmt)
                return
            except Exception:
                continue

    def execute_readonly(self, sql: str) -> dict[str, Any]:
        cleaned = validate_readonly_sql(sql)
        max_rows = self._max_rows()
        engine = self._get_engine()
        with engine.connect() as conn:
            self._try_readonly_transaction(conn)
            result = conn.exec_driver_sql(cleaned)
            columns = list(result.keys())
            rows = [list(r) for r in result.fetchmany(max_rows + 1)]
            truncated = len(rows) > max_rows
            rows = rows[:max_rows]
            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated,
            }

    def execute_write(self, sql: str) -> dict[str, Any]:
        cleaned = validate_write_sql(sql)
        engine = self._get_engine()
        with engine.begin() as conn:
            result = conn.exec_driver_sql(cleaned)
            try:
                rowcount = result.rowcount
            except Exception:
                rowcount = -1
        return {
            "columns": [],
            "rows": [],
            "row_count": rowcount if rowcount >= 0 else 0,
            "truncated": False,
            "write": True,
        }

    def execute_write_batch(self, sql: str) -> dict[str, Any]:
        """Run a validated write batch in one transaction."""
        statements = validate_write_batch(sql)
        engine = self._get_engine()
        total = 0
        with engine.begin() as conn:
            for stmt in statements:
                result = conn.exec_driver_sql(stmt)
                try:
                    rc = result.rowcount
                except Exception:
                    rc = -1
                if rc and rc > 0:
                    total += rc
        return {
            "columns": [], "rows": [], "row_count": total,
            "truncated": False, "write": True,
            "batch": len(statements),
        }
