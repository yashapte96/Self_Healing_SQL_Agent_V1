"""Generate a deterministic synthetic enterprise SQLite database.

Creates four related tables (customers, products, orders, support_tickets)
with realistic data, foreign keys, indexes, NULLs and intentional
data-quality edge cases.

Usage:
    python data/seed_db.py [--db-path data/enterprise.db]
"""

from __future__ import annotations

import argparse
import random
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

SEED = 20241222
MIN_DATE = date(2024, 1, 1)

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Sneha", "Arjun", "Ananya", "Vikram", "Kavya",
    "Rahul", "Divya", "Aditya", "Isha", "Nikhil", "Meera", "Sanjay", "Pooja",
    "Karan", "Neha", "Varun", "Aisha", "Deepak", "Ritu", "Manish", "Tara",
]
LAST_NAMES = [
    "Sharma", "Patel", "Verma", "Iyer", "Khan", "Mehta", "Reddy", "Nair",
    "Gupta", "Singh", "Das", "Joshi", "Kulkarni", "Chopra", "Malhotra", "Bose",
]
CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune", "Kolkata",
    "Ahmedabad", "Jaipur", "Lucknow",
]
COUNTRIES = ["India", "India", "India", "India", "Singapore", "UAE"]
INDUSTRIES = [
    "Technology", "Finance", "Healthcare", "Retail", "Manufacturing",
    "Education", "Logistics", "Media",
]

PRODUCTS = [
    ("Laptop Pro 15", "Electronics", 899.99),
    ("Wireless Mouse", "Electronics", 24.99),
    ("Mechanical Keyboard", "Electronics", 129.99),
    ("USB-C Hub 7-in-1", "Electronics", 49.99),
    ("Noise-Cancelling Headphones", "Electronics", 199.99),
    ("27-inch 4K Monitor", "Electronics", 349.99),
    ("Ergonomic Office Chair", "Furniture", 249.99),
    ("Standing Desk", "Furniture", 499.99),
    ("Bookshelf Oak", "Furniture", 179.99),
    ("Cloud Storage 1TB", "Software", 9.99),
    ("Team Collaboration Suite", "Software", 29.99),
    ("Antivirus Enterprise", "Software", 59.99),
    ("Video Conferencing Pro", "Software", 39.99),
    ("Notebook A5 Pack of 10", "Stationery", 14.99),
    ("Desk Organizer Set", "Stationery", 34.99),
    ("Whiteboard 4x6 ft", "Stationery", 89.99),
    ("Yoga Mat Premium", "Fitness", 39.99),
    ("Dumbbell Set 20kg", "Fitness", 79.99),
    ("Resistance Bands Kit", "Fitness", 29.99),
    ("Running Shoes Air", "Fitness", 119.99),
]

ORDER_STATUSES = ["completed", "completed", "completed", "pending", "shipped", "cancelled", "refunded"]
PAYMENT_METHODS = ["credit_card", "debit_card", "upi", "netbanking", "wallet", None]

TICKET_SUBJECTS = [
    "Cannot log in to account",
    "Billing discrepancy on invoice",
    "Product arrived damaged",
    "Request refund for cancelled order",
    "Slow application performance",
    "Missing item in delivered order",
    "How to update billing address",
    "Integration API returning errors",
    "Feature request: dark mode",
    "Password reset email not received",
    "Wrong product shipped",
    "Subscription renewal question",
]
TICKET_PRIORITIES = ["low", "medium", "medium", "high", "critical"]
TICKET_STATUSES = ["open", "in_progress", "resolved", "closed"]
TICKET_CHANNELS = ["email", "chat", "phone", "web_form"]


def _iso(d: date) -> str:
    return d.isoformat()


def _random_date(rng: random.Random, start: date, end: date) -> str:
    return _iso(start + timedelta(days=rng.randint(0, (end - start).days)))


def build_schema(conn: sqlite3.Connection) -> None:
    """Create tables, indexes and enable foreign key enforcement."""
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id   INTEGER PRIMARY KEY,
            first_name    TEXT NOT NULL,
            last_name     TEXT NOT NULL,
            email         TEXT NOT NULL UNIQUE,
            phone         TEXT,
            city          TEXT,
            country       TEXT,
            industry      TEXT,
            signup_date   TEXT NOT NULL,
            is_active     INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS products (
            product_id    INTEGER PRIMARY KEY,
            name          TEXT NOT NULL,
            category      TEXT NOT NULL,
            unit_price    REAL NOT NULL,
            stock_quantity INTEGER NOT NULL DEFAULT 0,
            is_discontinued INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id      INTEGER PRIMARY KEY,
            customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
            order_date    TEXT NOT NULL,
            status        TEXT NOT NULL,
            total_amount  REAL NOT NULL,
            discount_pct  REAL,
            payment_method TEXT,
            notes         TEXT
        );

        CREATE TABLE IF NOT EXISTS support_tickets (
            ticket_id     INTEGER PRIMARY KEY,
            customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
            order_id      INTEGER REFERENCES orders(order_id),
            subject       TEXT NOT NULL,
            priority      TEXT NOT NULL,
            status        TEXT NOT NULL,
            channel       TEXT NOT NULL,
            created_at    TEXT NOT NULL,
            resolved_at   TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_customers_city ON customers(city);
        CREATE INDEX IF NOT EXISTS idx_customers_signup_date ON customers(signup_date);
        CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
        CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);
        CREATE INDEX IF NOT EXISTS idx_orders_order_date ON orders(order_date);
        CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
        CREATE INDEX IF NOT EXISTS idx_tickets_customer_id ON support_tickets(customer_id);
        CREATE INDEX IF NOT EXISTS idx_tickets_status ON support_tickets(status);
        CREATE INDEX IF NOT EXISTS idx_tickets_created_at ON support_tickets(created_at);
        """
    )


def seed_database(db_path: Path) -> int:
    """(Re)create the database deterministically. Returns total row count."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    today = date(2025, 12, 1)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(
            "DROP TABLE IF EXISTS support_tickets;"
            "DROP TABLE IF EXISTS orders;"
            "DROP TABLE IF EXISTS products;"
            "DROP TABLE IF EXISTS customers;"
        )
        build_schema(conn)

        # --- customers: 60 rows ---
        used_emails: set[str] = set()
        for i in range(1, 61):
            first = rng.choice(FIRST_NAMES)
            last = rng.choice(LAST_NAMES)
            email = f"{first.lower()}.{last.lower()}{i}@example.com"
            while email in used_emails:
                email = f"{first.lower()}.{last.lower()}{i}.{rng.randint(1, 99)}@example.com"
            used_emails.add(email)
            # Edge cases: some NULL phone/city, a few inactive customers,
            # one malformed email-style data-quality issue via whitespace.
            phone = None if rng.random() < 0.15 else f"+91-{rng.randint(7000000000, 9999999999)}"
            city = None if rng.random() < 0.05 else rng.choice(CITIES)
            is_active = 0 if rng.random() < 0.08 else 1
            conn.execute(
                """INSERT INTO customers
                   (first_name, last_name, email, phone, city, country,
                    industry, signup_date, is_active)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    first,
                    last,
                    email,
                    phone,
                    city,
                    rng.choice(COUNTRIES),
                    rng.choice(INDUSTRIES),
                    _random_date(rng, date(2022, 1, 1), today),
                    is_active,
                ),
            )

        # --- products: 20 rows ---
        for name, category, price in PRODUCTS:
            conn.execute(
                """INSERT INTO products
                   (name, category, unit_price, stock_quantity, is_discontinued)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    name,
                    category,
                    price,
                    rng.randint(0, 500),
                    1 if rng.random() < 0.1 else 0,
                ),
            )

        # --- orders: 140 rows ---
        for _ in range(140):
            customer_id = rng.randint(1, 60)
            num_items = rng.randint(1, 4)
            total = 0.0
            order_lines = []
            for _ in range(num_items):
                product_id = rng.randint(1, len(PRODUCTS))
                qty = rng.randint(1, 3)
                order_lines.append((product_id, qty))
                total += PRODUCTS[product_id - 1][2] * qty
            discount = round(rng.uniform(0, 15), 2) if rng.random() < 0.3 else None
            if discount:
                total *= 1 - discount / 100
            # Edge case: occasional negative/zero-total refunded order noise.
            if rng.random() < 0.02:
                total = 0.0
            conn.execute(
                """INSERT INTO orders
                   (customer_id, order_date, status, total_amount, discount_pct,
                    payment_method, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    customer_id,
                    _random_date(rng, MIN_DATE, today),
                    rng.choice(ORDER_STATUSES),
                    round(total, 2),
                    discount,
                    rng.choice(PAYMENT_METHODS),
                    None if rng.random() < 0.7 else "Gift order" if rng.random() < 0.5 else "",
                ),
            )

        # --- support tickets: 80 rows ---
        for _ in range(80):
            created = _random_date(rng, MIN_DATE, today)
            status = rng.choice(TICKET_STATUSES)
            resolved = None
            if status in ("resolved", "closed"):
                resolved = _random_date(rng, date.fromisoformat(created), today)
            conn.execute(
                """INSERT INTO support_tickets
                   (customer_id, order_id, subject, priority, status, channel,
                    created_at, resolved_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    rng.randint(1, 60),
                    rng.randint(1, 140) if rng.random() < 0.6 else None,
                    rng.choice(TICKET_SUBJECTS),
                    rng.choice(TICKET_PRIORITIES),
                    status,
                    rng.choice(TICKET_CHANNELS),
                    created,
                    resolved,
                ),
            )

        conn.commit()
        total = sum(
            conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("customers", "products", "orders", "support_tickets")
        )
        return total
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed the enterprise SQLite database.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(__file__).resolve().parent / "enterprise.db",
        help="Output path for the SQLite database (default: data/enterprise.db)",
    )
    args = parser.parse_args()
    total = seed_database(args.db_path)
    print(f"Seeded {total} total records into {args.db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
