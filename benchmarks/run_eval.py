"""Benchmark harness for the self-healing SQL agent.

Modes:
    --mode mock   Deterministic offline mode: a scripted "perfect" LLM emits
                  the ground-truth SQL (a few questions intentionally fail
                  first to exercise the healing loop). No API keys needed.
    --mode live   Real LLM evaluation via the configured provider. Requires
                  GROQ_API_KEY / HF_TOKEN.

Accuracy is measured by comparing returned rows against the ground-truth
SQL executed directly against the same database - not just execution success.

Usage:
    python benchmarks/run_eval.py --mode mock
    python benchmarks/run_eval.py --mode live --provider groq
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.graph import execute_sql_safely, resolve_db_path, run_agent  # noqa: E402
from src.llm_client import GenerationResult, LLMClient  # noqa: E402
from src.schemas import SQLGenerationResponse  # noqa: E402


@dataclass
class BenchmarkQuestion:
    """One benchmark item with ground-truth SQL and optional first-attempt bug."""

    qid: str
    question: str
    expected_sql: str
    buggy_sql: str | None = None  # emitted on attempt 1 in mock mode when set


QUESTIONS: list[BenchmarkQuestion] = [
    BenchmarkQuestion(
        "Q01", "How many customers are in the database?",
        "SELECT COUNT(*) AS n FROM customers",
    ),
    BenchmarkQuestion(
        "Q02", "List the names of all products in the Electronics category.",
        "SELECT name FROM products WHERE category = 'Electronics' ORDER BY name",
    ),
    BenchmarkQuestion(
        "Q03", "Show the 5 most recent orders.",
        "SELECT order_id, order_date, total_amount FROM orders "
        "ORDER BY order_date DESC LIMIT 5",
    ),
    BenchmarkQuestion(
        "Q04", "What is the total revenue from completed orders?",
        "SELECT SUM(total_amount) AS revenue FROM orders WHERE status = 'completed'",
    ),
    BenchmarkQuestion(
        "Q05", "Which customers have placed more than 3 orders?",
        "SELECT c.first_name, c.last_name, COUNT(o.order_id) AS order_count "
        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
        "GROUP BY c.customer_id HAVING COUNT(o.order_id) > 3",
        buggy_sql="SELECT customer_name, COUNT(*) FROM customers "
                  "GROUP BY customer_name",
    ),
    BenchmarkQuestion(
        "Q06", "How many support tickets are still open?",
        "SELECT COUNT(*) AS n FROM support_tickets WHERE status = 'open'",
    ),
    BenchmarkQuestion(
        "Q07", "What is the average order value?",
        "SELECT AVG(total_amount) AS avg_value FROM orders",
    ),
    BenchmarkQuestion(
        "Q08", "Show orders placed in December 2024.",
        "SELECT order_id, order_date, total_amount FROM orders "
        "WHERE order_date >= '2024-12-01' AND order_date < '2025-01-01' "
        "ORDER BY order_date",
    ),
    BenchmarkQuestion(
        "Q09", "Which product category has the most products?",
        "SELECT category, COUNT(*) AS n FROM products GROUP BY category "
        "ORDER BY n DESC LIMIT 1",
    ),
    BenchmarkQuestion(
        "Q10", "List customers who have never placed an order.",
        "SELECT c.first_name, c.last_name FROM customers c "
        "LEFT JOIN orders o ON c.customer_id = o.customer_id "
        "WHERE o.order_id IS NULL",
        buggy_sql="SELECT first_name FROM customers WHERE order_id IS NULL",
    ),
    BenchmarkQuestion(
        "Q11", "What is the total amount spent by each customer in Mumbai?",
        "SELECT c.first_name, c.last_name, SUM(o.total_amount) AS spent "
        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
        "WHERE c.city = 'Mumbai' GROUP BY c.customer_id ORDER BY spent DESC",
    ),
    BenchmarkQuestion(
        "Q12", "How many high-priority tickets were created in the second half of 2024?",
        "SELECT COUNT(*) AS n FROM support_tickets "
        "WHERE priority = 'high' AND created_at >= '2024-07-01' "
        "AND created_at < '2025-01-01'",
    ),
    BenchmarkQuestion(
        "Q13", "Show the top 3 customers by total purchase value.",
        "SELECT c.first_name, c.last_name, SUM(o.total_amount) AS spent "
        "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
        "GROUP BY c.customer_id ORDER BY spent DESC LIMIT 3",
        buggy_sql="SELECT name, total FROM orders ORDER BY total DESC LIMIT 3",
    ),
    BenchmarkQuestion(
        "Q14", "How many orders have a discount applied?",
        "SELECT COUNT(*) AS n FROM orders WHERE discount_pct IS NOT NULL",
    ),
    BenchmarkQuestion(
        "Q15", "For each order status, show the number of orders and total revenue.",
        "SELECT status, COUNT(*) AS orders, SUM(total_amount) AS revenue "
        "FROM orders GROUP BY status ORDER BY status",
    ),
]


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

class MockLLM:
    """Returns ground-truth SQL; emits buggy_sql on the first attempt if set."""

    def __init__(self) -> None:
        self._calls = 0

    def generate(self, user_question: str, database_schema: str, *,
                 previous_sql: str | None = None,
                 error_message: str | None = None,
                 write_mode: bool = False,
                 dialect: str = "SQLite",
                 conversation_history: Any = None) -> GenerationResult:
        self._calls += 1
        # Find the question's ground truth.
        bq = next((q for q in QUESTIONS if q.question == user_question), None)
        if bq is None:
            raise ValueError(f"No benchmark entry for: {user_question}")
        sql = bq.expected_sql
        if bq.buggy_sql and self._calls == 1 and previous_sql is None:
            sql = bq.buggy_sql
        return GenerationResult(
            response=SQLGenerationResponse(
                sql_query=sql, reasoning="benchmark ground truth",
                tables_used=["orders"],
            ),
            provider="mock", model="mock-1",
        )

    def verify_sql(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {"verdict": "pass", "explanation": "ok"}

    def summarize_results(self, *a: Any, **k: Any) -> dict[str, Any]:
        return {"summary": "benchmark"}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass
class QuestionResult:
    qid: str
    question: str
    first_pass: bool
    healed_success: bool
    success: bool
    healed: bool
    latency: float
    attempts: int
    rows_match: bool
    error: str | None = None


def _rows_match(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Compare result multisets of row tuples (order-insensitive)."""
    a = Counter(tuple(r) for r in actual["rows"])
    e = Counter(tuple(r) for r in expected["rows"])
    return a == e and actual["row_count"] == expected["row_count"]


def _ground_truth(db_path: Path, sql: str) -> dict[str, Any]:
    return execute_sql_safely(db_path, sql)


def evaluate(db_path: Path, mode: str, provider: str) -> list[QuestionResult]:
    results: list[QuestionResult] = []
    for bq in QUESTIONS:
        llm = MockLLM() if mode == "mock" else LLMClient(primary=provider)
        start = time.monotonic()
        try:
            state = run_agent(bq.question, db_path=db_path, llm=llm, max_retries=3)
        except Exception as exc:
            results.append(QuestionResult(
                qid=bq.qid, question=bq.question, first_pass=False,
                healed_success=False, success=False, healed=False,
                latency=time.monotonic() - start, attempts=0,
                rows_match=False, error=str(exc),
            ))
            continue
        latency = time.monotonic() - start
        status = state.get("execution_status")
        attempts = len(state.get("attempt_history", []))
        first_pass = status == "success" and attempts == 1
        healed = bool(state.get("healed"))
        success = status == "success"
        rows_match = False
        if success:
            expected = _ground_truth(db_path, bq.expected_sql)
            rows_match = _rows_match(state["query_results"], expected)
            success = rows_match
        results.append(QuestionResult(
            qid=bq.qid, question=bq.question, first_pass=first_pass,
            healed_success=healed and success, success=success, healed=healed,
            latency=latency, attempts=attempts, rows_match=rows_match,
            error=state.get("error_message") if not success else None,
        ))
    return results


def summarize(results: list[QuestionResult], mode: str, provider: str) -> str:
    n = len(results)
    first_pass = sum(r.first_pass for r in results)
    post_heal = sum(r.success for r in results)
    healed_total = sum(r.healed for r in results)
    healed_ok = sum(r.healed_success for r in results)
    failed = n - post_heal
    avg_latency = sum(r.latency for r in results) / n if n else 0.0
    lines = [
        "# Self-Healing SQL Agent - Benchmark Report",
        "",
        f"- Mode: `{mode}`" + (f" (provider: `{provider}`)" if mode == "live" else " (offline mock LLM)"),
        f"- Questions: {n}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| First-Pass Accuracy | {first_pass}/{n} ({first_pass / n:.1%}) |",
        f"| Post-Healing Accuracy | {post_heal}/{n} ({post_heal / n:.1%}) |",
        f"| Healing Success Rate | {healed_ok}/{healed_total} ({healed_ok / healed_total:.1%}) |" if healed_total else "| Healing Success Rate | n/a (no heals needed) |",
        f"| Average Latency | {avg_latency:.2f}s |",
        f"| Total Failed Queries | {failed} |",
        "",
        "| ID | Question | Attempts | Healed | Result |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        outcome = "PASS" if r.success else ("FAIL" if not r.error else "ERROR")
        lines.append(
            f"| {r.qid} | {r.question} | {r.attempts} | "
            f"{'yes' if r.healed else 'no'} | {outcome} |"
        )
    lines.append("")
    lines.append(
        "> Accuracy compares returned rows against ground-truth SQL results "
        "on the same database, not merely whether SQL executed."
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the SQL agent.")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--provider", default="groq", choices=["groq", "huggingface"])
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "benchmarks" / "report.md")
    args = parser.parse_args()

    db_path = resolve_db_path(args.db_path)
    if not db_path.exists():
        print(f"Database not found: {db_path}. Run: python data/seed_db.py")
        return 2

    results = evaluate(db_path, args.mode, args.provider)
    report = summarize(results, args.mode, args.provider)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nReport written to {args.output}")
    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
