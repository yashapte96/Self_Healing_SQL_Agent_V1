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

from src.graph import resolve_db_path, run_agent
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
        choices=sorted(PROVIDERS),
        default=os.getenv("LLM_PROVIDER", "groq"),
        help="Primary LLM provider (default: groq)",
    )
    parser.add_argument("--db-path", type=Path, default=None,
                        help="Path to the SQLite database")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Max self-healing retries (0-3, default: 3)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    db_path = resolve_db_path(args.db_path)
    if not db_path.exists():
        print(f"Error: database not found at {db_path}")
        print("Generate it first with: python data/seed_db.py")
        return 2

    print(f"Question : {args.query}")
    print(f"Database : {db_path}")
    print(f"Provider : {args.provider} (fallback enabled)")
    print()

    start = time.monotonic()
    try:
        state = run_agent(
            args.query,
            db_path=db_path,
            provider=args.provider,
            max_retries=max(0, min(args.max_retries, 3)),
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

    status = state.get("execution_status")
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
