# Self-Healing SQL Agent - Benchmark Report

- Mode: `mock` (offline mock LLM)
- Questions: 15

| Metric | Value |
|---|---|
| First-Pass Accuracy | 12/15 (80.0%) |
| Post-Healing Accuracy | 15/15 (100.0%) |
| Healing Success Rate | 3/3 (100.0%) |
| Average Latency | 0.01s |
| Total Failed Queries | 0 |

| ID | Question | Attempts | Healed | Result |
|---|---|---|---|---|
| Q01 | How many customers are in the database? | 1 | no | PASS |
| Q02 | List the names of all products in the Electronics category. | 1 | no | PASS |
| Q03 | Show the 5 most recent orders. | 1 | no | PASS |
| Q04 | What is the total revenue from completed orders? | 1 | no | PASS |
| Q05 | Which customers have placed more than 3 orders? | 2 | yes | PASS |
| Q06 | How many support tickets are still open? | 1 | no | PASS |
| Q07 | What is the average order value? | 1 | no | PASS |
| Q08 | Show orders placed in December 2024. | 1 | no | PASS |
| Q09 | Which product category has the most products? | 1 | no | PASS |
| Q10 | List customers who have never placed an order. | 2 | yes | PASS |
| Q11 | What is the total amount spent by each customer in Mumbai? | 1 | no | PASS |
| Q12 | How many high-priority tickets were created in the second half of 2024? | 1 | no | PASS |
| Q13 | Show the top 3 customers by total purchase value. | 2 | yes | PASS |
| Q14 | How many orders have a discount applied? | 1 | no | PASS |
| Q15 | For each order status, show the number of orders and total revenue. | 1 | no | PASS |

> Accuracy compares returned rows against ground-truth SQL results on the same database, not merely whether SQL executed.