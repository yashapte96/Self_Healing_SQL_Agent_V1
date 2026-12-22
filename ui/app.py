"""Streamlit web UI for the self-healing SQL agent.

Run from the repo root:
    streamlit run ui/app.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
from src.db import DBTarget, resolve_target  # noqa: E402
from src.graph import confirm_pending_write, run_agent  # noqa: E402
from src.llm_client import PROVIDERS  # noqa: E402

load_dotenv()

st.set_page_config(page_title="Self-Healing SQL Agent", page_icon="🩹", layout="wide")
st.title("Self-Healing SQL Agent")
st.caption(
    "Natural language → validated SQL → guarded execution → "
    "error-driven self-healing"
)


def _whitelist(spec: str) -> None:
    """Add the spec to RW_ALLOWED_TARGETS for this session."""
    current = {i.strip() for i in os.getenv("RW_ALLOWED_TARGETS", "").split(",")
               if i.strip()}
    target = resolve_target(spec)
    current.add(target.location)
    current.add(target.spec)
    os.environ["RW_ALLOWED_TARGETS"] = ",".join(sorted(current))


def _render_results(results: dict[str, Any]) -> None:
    if results.get("write"):
        st.success(f"Write executed — {results['row_count']} row(s) affected.")
        return
    import pandas as pd

    st.dataframe(
        pd.DataFrame(results["rows"], columns=results["columns"]),
        use_container_width=True,
    )


def _render_state(state: dict[str, Any], target: DBTarget,
                  latency: float) -> None:
    attempts = state.get("attempt_history", [])
    cols = st.columns(4)
    cols[0].metric("Provider used", state.get("provider_used") or "-")
    cols[1].metric("Model", state.get("model_used") or "-")
    cols[2].metric("Attempts", len(attempts))
    cols[3].metric("Latency", f"{latency:.2f}s")

    healed = state.get("healed")
    status = state.get("execution_status")
    if healed:
        st.success("Self-healing occurred — the agent recovered from an "
                   "execution error.")
    elif status == "success":
        st.info("Solved on the first attempt — no healing needed.")

    st.subheader("Generated SQL")
    st.code(state.get("generated_sql") or "", language="sql")

    with st.expander("LLM reasoning"):
        st.write(state.get("reasoning") or "-")

    if status == "success":
        results = state["query_results"]
        suffix = ", truncated" if results.get("truncated") else ""
        st.subheader(f"Results ({results['row_count']} rows{suffix})")
        _render_results(results)
    elif status == "security_violation":
        st.error(f"Blocked by security policy: {state.get('error_message')}")
    elif status == "pending_write":
        st.warning("The agent proposed a **write** on a whitelisted target. "
                   "Confirm below to execute it.")
    else:
        st.error(f"Query failed after retries: {state.get('error_message')}")

    with st.expander("Attempt history"):
        for a in attempts:
            st.markdown(
                f"**Attempt {a['attempt']}** — provider `{a.get('provider')}`, "
                f"model `{a.get('model')}`"
            )
            st.code(a.get("sql") or "", language="sql")
            if a.get("error"):
                st.error(a["error"])
            elif a.get("row_count") is not None:
                st.caption(f"OK — {a['row_count']} row(s)")


# ------------------------------ Sidebar -----------------------------------
with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("Provider", ["auto", *sorted(PROVIDERS)], index=0,
                  help="auto races all configured providers and uses the fastest valid response")
    db_spec_input = st.text_input(
        "Database (path or connection URL)",
        value=os.getenv("DATABASE_PATH", "data/enterprise.db"),
        help="SQLite file path, or a SQLAlchemy URL like "
             "postgresql+psycopg2://user:pass@host/db",
    )
    max_retries = st.slider("Max healing retries", 0, 3, 3)
    if st.button("Test connection", help="Verify the database above is reachable"):
        spec = db_spec_input.strip() or None
        try:
            target = resolve_target(spec)
            schema = target.backend.inspect_schema()
            n_tables = sum(1 for line in schema.splitlines() if line.startswith("Table "))
            st.session_state["conn_test"] = (
                True,
                f"Connected ({target.kind}, {target.dialect.split(':')[0].strip()}) "
                f"— {n_tables} table(s) found.",
            )
        except Exception as exc:  # surface connection errors cleanly
            st.session_state["conn_test"] = (False, str(exc))
    conn_test = st.session_state.get("conn_test")
    if conn_test:
        ok, msg = conn_test
        (st.success if ok else st.error)(msg)
    allow_writes = st.checkbox(
        "Allow writes on this database",
        value=False,
        help="Whitelists this target for INSERT/UPDATE/DELETE/CREATE TABLE. "
             "Every write still requires per-query confirmation. "
             "Other DDL (DROP/ALTER) is never allowed.",
    )
    st.divider()
    st.markdown("**Providers**")
    for name, cfg in PROVIDERS.items():
        has_key = bool(os.getenv(cfg.api_key_env))
        st.markdown(f"- `{name}` — {'✅ key set' if has_key else '⚠️ no key'}")

# ------------------------------ Main --------------------------------------
question = st.text_area(
    "Ask a question about the data",
    placeholder='e.g. "Show the top 5 customers by purchase value" or '
                '"Update order 1 notes to checked"',
    height=100,
)

if st.button("Run query", type="primary", disabled=not question.strip()):
    target = resolve_target(db_spec_input.strip() or None)
    if target.kind == "sqlite" and not Path(target.location).exists():
        st.error(f"Database not found: `{target.location}` — "
                 "run `python data/seed_db.py` first.")
        st.stop()
    if allow_writes:
        _whitelist(db_spec_input.strip())
        target = resolve_target(db_spec_input.strip() or None)

    with st.spinner("Generating and executing SQL (self-healing enabled)…"):
        start = time.monotonic()
        try:
            state = run_agent(
                question.strip(),
                db_spec=target.spec,
                provider=provider,
                max_retries=max_retries,
                allow_writes=allow_writes,
            )
        except Exception as exc:  # surface cleanly in UI
            st.error(f"Agent failed: {exc}")
            st.stop()
        latency = time.monotonic() - start

    st.session_state["last_state"] = state
    st.session_state["last_latency"] = latency
    _render_state(state, target, latency)

# ----------------- Pending write confirmation ------------------------------
state = st.session_state.get("last_state")
if state and state.get("execution_status") == "pending_write":
    pending = state.get("pending_write") or {}
    st.warning("The agent wants to run a **write** on a whitelisted target.")
    st.code(pending.get("sql") or "", language="sql")
    c1, c2 = st.columns(2)
    if c1.button("Confirm & execute", type="primary"):
        try:
            update = confirm_pending_write(state)
            state.update(update)
            st.session_state["last_state"] = state
            st.success("Write executed.")
            st.rerun()
        except Exception as exc:
            st.error(f"Write failed: {exc}")
    if c2.button("Discard"):
        state["execution_status"] = "failed"
        state["pending_write"] = None
        st.session_state["last_state"] = state
        st.rerun()
elif not question.strip() and not state:
    st.info("Enter a question above and click **Run query**.")
