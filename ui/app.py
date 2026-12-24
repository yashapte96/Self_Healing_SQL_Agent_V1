"""Streamlit web UI for the self-healing SQL agent.

Run from the repo root:
    python app.py   (or: streamlit run ui/app.py)
"""

from __future__ import annotations

import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402
from src import chat_store  # noqa: E402
from src.db import DBTarget, resolve_target  # noqa: E402
from src.graph import confirm_pending_write, run_agent  # noqa: E402
from src.llm_client import PROVIDERS  # noqa: E402

load_dotenv()

st.set_page_config(page_title="Self-Healing SQL Agent",
                   page_icon=":material/healing:",
                   layout="wide")

# ------------------------------ Helpers ------------------------------------

SUGGESTIONS = {
    ":blue[:material/bar_chart:] Top customers by spend":
        "Show the top 5 customers by purchase value",
    ":green[:material/list_alt:] Open support tickets":
        "How many support tickets are still open?",
    ":orange[:material/inventory_2:] Product mix":
        "Show products grouped by category",
}


def _whitelist(spec: str) -> None:
    """Add the spec to RW_ALLOWED_TARGETS for this session."""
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
                "column": parts[0],
                "type": parts[1] if len(parts) > 1 else "",
                "pk": "yes" if is_pk else "",
            })
        tables[name.strip()] = {"columns": columns,
                                "foreign_keys": fks_text.strip()}
    return tables


_CLAUSE_BREAK = re.compile(
    r"\b(SELECT|FROM|WHERE|GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT|UNION|"
    r"INSERT\s+INTO|UPDATE|DELETE\s+FROM|VALUES|CREATE\s+TABLE)\b",
    re.IGNORECASE,
)


def _pretty_sql(sql: str | None) -> str:
    """Lightweight SQL formatter: one clause per line, columns indented.

    Breaks before top-level clause keywords and after commas inside
    parentheses, while respecting quotes and bracketed identifiers.
    """
    if not sql:
        return ""
    out: list[str] = []
    depth = 0
    i = 0
    n = len(sql)
    pending_space = False
    while i < n:
        ch = sql[i]
        # Quoted strings / bracketed identifiers pass through untouched.
        if ch in "'\"`":
            if pending_space and out and not out[-1].endswith(("\n", " ")):
                out.append(" ")
            j = i + 1
            while j < n:
                if sql[j] == ch:
                    if j + 1 < n and sql[j + 1] == ch:  # escaped '' or ""
                        j += 2
                        continue
                    break
                j += 1
            out.append(sql[i:j + 1])
            i = j + 1
            pending_space = False
            continue
        if ch == "[":
            if pending_space and out and not out[-1].endswith(("\n", " ")):
                out.append(" ")
            j = sql.find("]", i + 1)
            j = n - 1 if j == -1 else j
            out.append(sql[i:j + 1])
            i = j + 1
            pending_space = False
            continue
        if ch == "(":
            if pending_space and out and not out[-1].endswith(("\n", " ")):
                out.append(" ")
            depth += 1
            out.append("(")
            i += 1
            pending_space = False
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            out.append(")")
            i += 1
            pending_space = False
            continue
        if ch == ";" and depth == 0:
            out.append(";\n")
            i += 1
            pending_space = False
            continue
        if ch == "," and depth <= 1:
            out.append(",\n" + "    " * max(depth, 1))
            i += 1
            pending_space = False
            continue
        if ch.isspace():
            pending_space = True
            i += 1
            continue
        # Clause keyword at top level -> newline before it.
        m = _CLAUSE_BREAK.match(sql, i)
        # only break if preceded by a whitespace boundary
        if (m and depth == 0 and out
                and not out[-1].endswith("\n")
                and (pending_space or sql[i - 1].isspace())):
            out.append("\n")
        if pending_space and out and not out[-1].endswith(("\n", " ")):
            out.append(" ")
        pending_space = False
        # copy the whole keyword match if we broke on one
        if m and depth == 0:
            out.append(m.group(0).upper())
            i = m.end()
            continue
        out.append(ch)
        i += 1
    text = "".join(out)
    # collapse space runs (but keep newline indentation), trim before \n
    text = re.sub(r"(?<!\n)[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)
    return text.strip()


def _render_results(results: dict[str, Any]) -> None:
    if results.get("write"):
        batch = results.get("batch")
        suffix = f" ({batch} statements)" if batch else ""
        st.success(f"Write executed{suffix} — "
                   f"{results['row_count']} row(s) affected.",
                   title="Write complete")
        return
    import pandas as pd
    sections = results.get("sections") or []
    if sections:
        for i, section in enumerate(sections, 1):
            st.caption(f"Query {i} — {section['row_count']} row(s)")
            st.code(_pretty_sql(section.get("sql")), language="sql")
            st.dataframe(
                pd.DataFrame(section["rows"],
                             columns=section["columns"]),
                width="stretch", hide_index=True,
            )
        return
    st.dataframe(
        pd.DataFrame(results["rows"], columns=results["columns"]),
        width="stretch",
    )


def _render_state(state: dict[str, Any], target: DBTarget,
                  latency: float) -> None:
    """Render the assistant's reply inside the current chat message."""
    attempts = state.get("attempt_history", [])
    cols = st.columns(5)
    cols[0].metric("Provider", state.get("provider_used") or "-")
    cols[1].metric("Model", (state.get("model_used") or "-")[:28])
    cols[2].metric("Attempts", len(attempts))
    cols[3].metric("Latency", f"{latency:.2f}s")
    cols[4].metric(
        "Rows", (state.get("query_results") or {}).get("row_count", "-"))

    healed = state.get("healed")
    status = state.get("execution_status")
    if healed:
        st.success(
            "Self-healing occurred — the agent recovered from an execution "
            "error.",
            title="Recovered",
        )
    elif status == "success":
        st.info("Solved on the first attempt — no healing needed.",
                title="First try")

    if state.get("result_summary"):
        st.info(state["result_summary"], title="Summary")

    verification = state.get("verification")
    if verification and verification.get("verdict") == "fail":
        st.warning(f"Semantic check flagged this answer: "
                   f"{verification.get('explanation')}",
                   title="Verification failed")
    elif verification and verification.get("verdict") == "pass":
        st.caption(":material/verified: Semantically verified against "
                   "the question")

    with st.expander("Generated SQL", expanded=True):
        st.code(_pretty_sql(state.get("generated_sql")), language="sql")

    with st.status("Agent reasoning", type="compact", state="complete"):
        st.markdown(state.get("reasoning") or "-")

    if status == "success":
        results = state["query_results"]
        suffix = ", truncated" if results.get("truncated") else ""
        st.subheader(f"Results ({results['row_count']} rows{suffix})")
        _render_results(results)
    elif status == "security_violation":
        st.error(f"Blocked by security policy: "
                 f"{state.get('error_message')}",
                 title="Security violation")
    elif status == "pending_write":
        st.warning("The agent proposed a **write/admin** statement on a "
                   "whitelisted target. Confirm below to execute it.",
                   title="Approval needed")
    else:
        st.error(f"Query failed after retries: "
                 f"{state.get('error_message')}",
                 title="Failed")

    with st.expander("Attempt history"):
        for a in attempts:
            st.markdown(
                f"**Attempt {a['attempt']}** — `{a.get('provider')}` / "
                f"`{a.get('model')}`")
            st.code(_pretty_sql(a.get("sql")), language="sql")
            if a.get("error"):
                st.error(a["error"])
            elif a.get("row_count") is not None:
                st.caption(f"OK — {a['row_count']} row(s)")


def _record_turn(chat: dict[str, Any], question: str, state: dict[str, Any],
                 latency: float | None = None) -> None:
    """Append a turn to the chat transcript (all terminal states)."""
    status_now = state.get("execution_status")
    if status_now == "pending_write":
        # No transcript/stats yet, but the pending state must be stored so
        # the confirm/discard flow can find it.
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


# --------------------------- Current chat ----------------------------------
chat = chat_store.get_chat(st.session_state.get("chat_id"))
st.session_state["chat_id"] = chat["id"]


# ------------------------------ Sidebar ------------------------------------
with st.sidebar:
    st.header("Chats")

    def _new_chat() -> None:
        st.session_state["chat_id"] = None

    st.button("New chat", icon=":material/edit_square:",
              width="stretch", type="primary", on_click=_new_chat)

    st.caption("Recent")
    current_id = st.session_state.get("chat_id")
    recent = [c for c in chat_store.list_chats() if c.get("turns")][:12]
    with st.container(gap="small"):
        for c in recent:
            label = ("**" + c.get("title", "New chat") + "**"
                     if c["id"] == current_id else c.get("title",
                                                        "New chat"))
            st.button(
                label, type="tertiary", wrap=False,
                key=f"chat_{c['id']}",
                on_click=lambda cid=c["id"]:
                    st.session_state.update(chat_id=cid),
            )

    st.divider()
    st.header("Agent configuration")

    provider = st.selectbox(
        "Provider", ["auto", *sorted(PROVIDERS)], index=0,
        help="auto races all configured providers - fastest valid "
             "response wins",
    )
    db_spec_input = st.text_input(
        "Database (path or connection string)",
        value=os.getenv("DATABASE_PATH", "data/enterprise.db"),
        help="SQLite path, SQLAlchemy URL, or OLE DB string "
             "(Provider=SQLOLEDB.1;Data Source=...;Initial Catalog=...)",
    )
    if st.button("Test connection", icon=":material/cable:"):
        spec = db_spec_input.strip() or None
        try:
            target = resolve_target(spec)
            schema = target.backend.inspect_schema()
            n = sum(1 for line in schema.splitlines()
                    if line.startswith("Table "))
            st.session_state["conn_test"] = (
                True,
                f"Connected ({target.kind} · "
                f"{target.dialect.split(':')[0].strip()}) — "
                f"{n} table(s) found.",
            )
        except Exception as exc:
            st.session_state["conn_test"] = (False, str(exc))
    conn_test = st.session_state.get("conn_test")
    if conn_test:
        (st.success if conn_test[0] else st.error)(conn_test[1],
                                                  title="Connection")

    max_retries = st.slider("Max healing retries", 0, 3, 3)
    allow_writes = st.checkbox(
        "Allow writes on this database", value=False,
        help="Whitelists this target for INSERT/UPDATE/DELETE/CREATE "
             "TABLE and admin ops (DROP/ALTER/INDEX/PRAGMA/ATTACH). "
             "Every non-SELECT still requires per-query confirmation.",
    )

    st.divider()
    st.subheader("Session stats")
    stats = chat["stats"]
    c1, c2 = st.columns(2)
    c1.metric("Queries", stats["queries"])
    c2.metric("Self-healed", stats["healed"])
    c3, c4 = st.columns(2)
    c3.metric("Failures", stats["fails"])
    c4.metric("Avg latency",
              f"{stats['latency_total'] / stats['queries']:.2f}s"
              if stats["queries"] else "-")
    if stats["providers"]:
        st.caption("Provider usage: " + ", ".join(
            f"{k}x{v}" for k, v in stats["providers"].items()))

    st.divider()
    st.markdown("**Provider keys**")
    for name, cfg in PROVIDERS.items():
        has_key = bool(os.getenv(cfg.api_key_env))
        st.markdown(f"- `{name}` — {'key set' if has_key else 'no key'}")


# ------------------------------ Header -------------------------------------
st.title("Self-Healing SQL Agent")
st.caption("Natural language → SQL → guarded execution → "
           "error-driven self-healing → verified, summarized results")

# ------------------------------ Layout -------------------------------------
chat_col, info_col = st.columns([5, 2])

with chat_col:
    # Chat transcript (persisted per chat)
    for turn in chat["turns"]:
        with st.chat_message("user", avatar=":material/person:"):
            st.write(turn["question"])
        with st.chat_message("assistant",
                             avatar=":material/healing:"):
            t_status = turn.get("status", "success")
            if t_status == "success":
                if turn.get("summary"):
                    st.write(turn["summary"])
            elif t_status == "pending_write":
                st.write("Write request awaiting confirmation.")
            else:
                st.error(turn.get("note")
                         or f"Query failed ({t_status})",
                         title="Failed")
            st.code(_pretty_sql(turn.get("sql")), language="sql")
            st.caption(f"{turn.get('row_count', 0)} row(s)")
            st.feedback("thumbs",
                        key=f"fb_{turn.get('id', turn.get('question'))}",
                        persist_state="session")

    # Start-screen suggestions
    suggestion_slot = st.empty()
    prompt = st.chat_input(
        "Ask about your data…", submit_mode="disable")
    if not chat["turns"]:
        selected = suggestion_slot.pills(
            "Try asking:", list(SUGGESTIONS.keys()),
            label_visibility="collapsed")
        if selected:
            prompt = SUGGESTIONS[selected]
    else:
        suggestion_slot.empty()

    if prompt:
        target = resolve_target(db_spec_input.strip() or None)
        if target.kind == "sqlite" and not Path(target.location).exists():
            st.error(f"Database not found: `{target.location}` — run "
                     "`python data/seed_db.py` first.",
                     title="Database missing")
        else:
            if allow_writes:
                _whitelist(db_spec_input.strip())
                target = resolve_target(db_spec_input.strip() or None)

            with st.chat_message("user", avatar=":material/person:"):
                st.write(prompt)

            with st.chat_message("assistant",
                                 avatar=":material/healing:"):
                with st.spinner("Generating and executing SQL "
                                "(self-healing enabled)…"):
                    start = time.monotonic()
                    try:
                        state = run_agent(
                            prompt,
                            db_spec=target.spec,
                            provider=provider,
                            max_retries=max_retries,
                            allow_writes=allow_writes,
                            history=chat["llm_history"],
                        )
                    except Exception as exc:
                        st.error(f"Agent failed: {exc}",
                                 title="Agent error")
                        state = None
                    latency = time.monotonic() - start

                if state is not None:
                    _record_turn(chat, prompt, state, latency)
                    chat_store.save_chat(chat)
                    _render_state(state, target, latency)
                    st.feedback("thumbs",
                                key=f"fb_live_{uuid.uuid4().hex}",
                                persist_state="session")
                st.rerun()

    # Pending write confirmation (per chat)
    state = chat.get("last_state")
    if state and state.get("execution_status") == "pending_write":
        pending = state.get("pending_write") or {}
        st.warning("The agent wants to run a **write/admin** statement "
                   "on a whitelisted target.", title="Approval needed")
        st.code(_pretty_sql(pending.get("sql")), language="sql")
        c1, c2 = st.columns(2)
        if c1.button("Confirm & execute", type="primary",
                     icon=":material/check:"):
            try:
                update = confirm_pending_write(state)
                state.update(update)
                chat["last_state"] = state
                results = state.get("query_results") or {}
                chat["turns"].append({
                    "id": uuid.uuid4().hex,
                    "question": state.get("user_question", ""),
                    "sql": state.get("generated_sql"),
                    "summary": f"Write executed — "
                               f"{results.get('row_count', 0)} "
                               "row(s) affected.",
                    "status": "success",
                    "row_count": results.get("row_count", 0),
                })
                st.session_state["schema_v"] = \
                    st.session_state.get("schema_v", 0) + 1
                chat_store.save_chat(chat)
                st.success("Write executed.", title="Done")
                st.rerun()
            except Exception as exc:
                # Self-heal once: feed the exact DB error back and let the
                # agent regenerate the write statement.
                repairs = chat.get("write_repairs", 0)
                if repairs < 1:
                    chat["write_repairs"] = repairs + 1
                    chat["last_state"] = state
                    chat_store.save_chat(chat)
                    with st.spinner("Write failed - regenerating a fixed "
                                    "statement…"):
                        try:
                            state = run_agent(
                                state.get("user_question", ""),
                                db_spec=state.get("db_spec"),
                                provider=provider,
                                max_retries=max_retries,
                                allow_writes=allow_writes,
                                history=chat["llm_history"],
                                previous_sql=(state.get("pending_write")
                                              or {}).get("sql")
                                             or state.get("generated_sql"),
                                repair_error=str(exc),
                            )
                            chat["last_state"] = state
                            chat["llm_history"] = state.get(
                                "conversation_history", [])
                            r_status = state.get("execution_status")
                            if r_status == "pending_write":
                                st.warning("Regenerated SQL below - "
                                           "review and confirm again.",
                                           title="Repair ready")
                            else:
                                chat["turns"].append({
                                    "id": uuid.uuid4().hex,
                                    "question": state.get(
                                        "user_question", ""),
                                    "sql": state.get("generated_sql"),
                                    "summary": None,
                                    "note": state.get("error_message")
                                            or f"Repair failed "
                                               f"({r_status})",
                                    "status": r_status or "failed",
                                    "row_count": 0,
                                })
                                st.error(f"Repair failed: "
                                         f"{state.get('error_message')}",
                                         title="Repair failed")
                            chat_store.save_chat(chat)
                            st.rerun()
                        except Exception as exc2:
                            st.error(f"Write failed: {exc} | repair "
                                     f"error: {exc2}", title="Write error")
                else:
                    st.error(f"Write failed: {exc}", title="Write error")
        if c2.button("Discard", icon=":material/delete:"):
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
            st.rerun()

with info_col:
    st.subheader("Database explorer")
    spec = db_spec_input.strip() or os.getenv(
        "DATABASE_PATH", "data/enterprise.db")
    schema_v = st.session_state.get("schema_v", 0)
    cache_key = f"schema::{spec}::{schema_v}"
    refresh_col, _ = st.columns([1, 3])
    if refresh_col.button("Refresh schema", icon=":material/refresh:",
                          key="schema_refresh"):
        st.session_state["schema_v"] = schema_v + 1
        st.rerun()
    if cache_key not in st.session_state:
        try:
            t = resolve_target(spec)
            st.session_state[cache_key] = t.backend.inspect_schema()
        except Exception as exc:
            st.session_state[cache_key] = f"__ERROR__{exc}"
    schema_text = st.session_state[cache_key]
    if schema_text.startswith("__ERROR__"):
        st.error(schema_text[9:], title="Schema error")
    else:
        tables = _schema_tables(schema_text)
        st.caption(f"{len(tables)} table(s)")
        if tables:
            picked = st.selectbox("Table", list(tables),
                                  key="schema_table_pick")
            import pandas as pd
            st.dataframe(
                pd.DataFrame(tables[picked]["columns"]),
                hide_index=True, width="stretch", height=280,
            )
            if tables[picked]["foreign_keys"]:
                st.caption("FKs: " + tables[picked]["foreign_keys"])
