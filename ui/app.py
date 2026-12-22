"""Streamlit web UI for the self-healing SQL agent.

Run from the repo root:
    streamlit run ui/app.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
from src.graph import resolve_db_path, run_agent  # noqa: E402
from src.llm_client import PROVIDERS  # noqa: E402

load_dotenv()

st.set_page_config(page_title="Self-Healing SQL Agent", page_icon="🩹", layout="wide")
st.title("Self-Healing SQL Agent")
st.caption("Natural language → validated SQL → read-only execution → error-driven self-healing")

# ------------------------------ Sidebar -----------------------------------
with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("Primary provider", sorted(PROVIDERS), index=0)
    db_path_input = st.text_input(
        "Database path", value=str(resolve_db_path(None))
    )
    max_retries = st.slider("Max healing retries", 0, 3, 3)
    st.divider()
    st.markdown("**Providers**")
    for name, cfg in PROVIDERS.items():
        import os
        has_key = bool(os.getenv(cfg.api_key_env))
        st.markdown(f"- `{name}` — {'✅ key set' if has_key else '⚠️ no key'}")

# ------------------------------ Main --------------------------------------
question = st.text_area(
    "Ask a question about the enterprise data",
    placeholder='e.g. "Show the top 5 customers by purchase value"',
    height=100,
)

if st.button("Run query", type="primary", disabled=not question.strip()):
    db_path = resolve_db_path(db_path_input.strip() or None)
    if not db_path.exists():
        st.error(f"Database not found: `{db_path}` — run `python data/seed_db.py` first.")
        st.stop()

    with st.spinner("Generating and executing SQL (self-healing enabled)…"):
        start = time.monotonic()
        try:
            state = run_agent(
                question.strip(),
                db_path=db_path,
                provider=provider,
                max_retries=max_retries,
            )
        except Exception as exc:
            st.error(f"Agent failed: {exc}")
            st.stop()
        latency = time.monotonic() - start

    attempts = state.get("attempt_history", [])
    cols = st.columns(4)
    cols[0].metric("Provider used", state.get("provider_used") or "-")
    cols[1].metric("Model", state.get("model_used") or "-")
    cols[2].metric("Attempts", len(attempts))
    cols[3].metric("Latency", f"{latency:.2f}s")

    healed = state.get("healed")
    status = state.get("execution_status")
    if healed:
        st.success("Self-healing occurred — the agent recovered from an execution error.")
    elif status == "success":
        st.info("Solved on the first attempt — no healing needed.")

    st.subheader("Generated SQL")
    st.code(state.get("generated_sql") or "", language="sql")

    with st.expander("LLM reasoning"):
        st.write(state.get("reasoning") or "-")

    if status == "success":
        results = state["query_results"]
        st.subheader(f"Results ({results['row_count']} rows"
                     + (", truncated" if results.get("truncated") else "") + ")")
        import pandas as pd
        st.dataframe(pd.DataFrame(results["rows"], columns=results["columns"]),
                     use_container_width=True)
    elif status == "security_violation":
        st.error(f"Blocked by security policy: {state.get('error_message')}")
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
                st.caption(f"OK — {a['row_count']} row(s) returned")
else:
    st.info("Enter a question above and click **Run query**.")
