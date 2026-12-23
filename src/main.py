"""CLI for the self-healing SQL agent.

Usage:
    python -m src.main --query "Show the top 5 customers by purchase value" --provider groq
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from src.db import resolve_target
from src.graph import confirm_pending_write, run_agent
from src.llm_client import PROVIDERS
from src.schemas import AgentState

logger = logging.getLogger("self_healing_sql_agent")


def _print_results(state: AgentState) -> None:
    results = state.get("query_results")
    if not results:
        print("No results returned.")
        return
    columns = results["columns"]
    rows = results["rows"]
    widths = [len(str(c)) for c in columns]
    str_rows = [[str(v) for v in r] for r in rows]
    for r in str_rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    sep = "-+-".join("-" * w for w in widths)
    header = " | ".join(str(c).ljust(w) for c, w in zip(columns, widths, strict=False))
    print(header)
    print(sep)
    for r in str_rows:
        print(" | ".join(cell.ljust(w) for cell, w in zip(r, widths, strict=False)))
    print(f"({results['row_count']} row(s)"
          + (", truncated at row limit)" if results.get("truncated") else ")"))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Query an enterprise SQLite database in natural language."
    )
    parser.add_argument("--query", required=True, help="Natural-language question")
    parser.add_argument(
        "--provider",
        choices=["auto", *sorted(PROVIDERS)],
        default=os.getenv("LLM_PROVIDER", "auto"),
        help="Primary LLM provider (default: groq)",
    )
    parser.add_argument("--db-path", type=str, default=None,
                        help="SQLite path or SQLAlchemy URL "
                             "(e.g. postgresql+psycopg2://user:pass@host/db)")
    parser.add_argument("--allow-writes", action="store_true",
                        help="Allow the agent to propose INSERT/UPDATE/DELETE "
                             "on whitelisted targets (still requires "
                             "interactive confirmation)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Max self-healing retries (0-3, default: 3)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    target = resolve_target(args.db_path)
    if target.kind == "sqlite" and not Path(target.location).exists():
        print(f"Error: database not found at {target.location}")
        print("Generate it first with: python data/seed_db.py")
        return 2

    print(f"Question : {args.query}")
    print(f"Database : {target.location} ({target.kind})")
    print(f"RW policy : {'whitelisted' if target.rw_allowed else 'read-only'}")
    print(f"Provider : {args.provider} (fallback enabled)")
    print()

    start = time.monotonic()
    try:
        state = run_agent(
            args.query,
            db_spec=target.spec,
            provider=args.provider,
            max_retries=max(0, min(args.max_retries, 3)),
            allow_writes=args.allow_writes,
        )
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    latency = time.monotonic() - start

    attempts = state.get("attempt_history", [])
    print(f"Provider used : {state.get('provider_used')} "
          f"(model: {state.get('model_used')})")
    print(f"Generated SQL : {state.get('generated_sql')}")
    print(f"Reasoning     : {state.get('reasoning')}")
    print(f"Attempts      : {len(attempts)}")
    print(f"Self-healed   : {'yes' if state.get('healed') else 'no'}")
    verification = state.get("verification")
    if verification:
        verdict = verification.get("verdict", "?")
        print(f"Verified      : {verdict}"
              + (f" ({verification.get('explanation')})"
                 if verification.get("explanation") else ""))
    if state.get("result_summary"):
        print(f"Summary       : {state['result_summary']}")

    status = state.get("execution_status")
    if status == "pending_write":
        pending = state.get("pending_write") or {}
        print("Status        : awaiting write confirmation")
        print(f"Proposed SQL  : {pending.get('sql')}")
        print(f"Target        : {target.location} (whitelisted)")
        answer = input("Execute this write? [y/N] ").strip().lower()
        if answer == "y":
            try:
                update = confirm_pending_write(state)
                state.update(update)
                status = "success"
                print("Write executed.")
                _print_results(state)
            except Exception as exc:
                print(f"Write failed: {exc}")
                return 1
        else:
            print("Write cancelled.")
            return 0
    if status == "success":
        print("Status        : success")
        print()
        _print_results(state)
    elif status == "security_violation":
        print("Status        : blocked by security policy")
        print(f"Reason        : {state.get('error_message')}")
        return 3
    else:
        print("Status        : failed")
        print(f"Last error    : {state.get('error_message')}")
        if attempts:
            for a in attempts:
                print(f"  attempt {a['attempt']}: {a.get('error') or 'ok'}")
        return 1

    print(f"\nTotal latency : {latency:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
