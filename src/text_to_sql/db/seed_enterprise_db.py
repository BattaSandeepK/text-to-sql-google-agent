"""Seeds an enterprise analytics SQLite warehouse and historical NL-to-SQL logs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


SCHEMA_DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS regions (
    region_id INTEGER PRIMARY KEY,
    region_name TEXT NOT NULL UNIQUE,
    country_group TEXT NOT NULL,
    currency TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS departments (
    department_id INTEGER PRIMARY KEY,
    department_name TEXT NOT NULL UNIQUE,
    annual_budget_usd REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS employees (
    employee_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL,
    department_id INTEGER NOT NULL,
    region_id INTEGER NOT NULL,
    hire_date TEXT NOT NULL,
    FOREIGN KEY (department_id) REFERENCES departments(department_id),
    FOREIGN KEY (region_id) REFERENCES regions(region_id)
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    company_name TEXT NOT NULL,
    industry TEXT NOT NULL,
    tier TEXT NOT NULL,
    region_id INTEGER NOT NULL,
    account_manager_id INTEGER NOT NULL,
    signup_date TEXT NOT NULL,
    FOREIGN KEY (region_id) REFERENCES regions(region_id),
    FOREIGN KEY (account_manager_id) REFERENCES employees(employee_id)
);

CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL UNIQUE,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price_usd REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    sales_rep_id INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    discount_pct REAL NOT NULL DEFAULT 0.0,
    total_amount_usd REAL NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (sales_rep_id) REFERENCES employees(employee_id)
);

CREATE TABLE IF NOT EXISTS order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price_usd REAL NOT NULL,
    line_total_usd REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    assigned_employee_id INTEGER NOT NULL,
    created_date TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL,
    resolution_hours REAL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (assigned_employee_id) REFERENCES employees(employee_id)
);

CREATE TABLE IF NOT EXISTS revenue_targets (
    target_id INTEGER PRIMARY KEY,
    region_id INTEGER NOT NULL,
    fiscal_quarter TEXT NOT NULL,
    target_revenue_usd REAL NOT NULL,
    FOREIGN KEY (region_id) REFERENCES regions(region_id)
);
"""

HISTORICAL_FEW_SHOT_QUERIES = [
    {
        "id": "hist_001",
        "question": "What is the total completed revenue by region?",
        "sql": (
            "SELECT r.region_name, ROUND(SUM(o.total_amount_usd), 2) AS total_revenue_usd, "
            "COUNT(o.order_id) AS completed_orders "
            "FROM orders o "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "JOIN regions r ON c.region_id = r.region_id "
            "WHERE o.status = 'completed' "
            "GROUP BY r.region_name "
            "ORDER BY total_revenue_usd DESC;"
        ),
        "tables": ["orders", "customers", "regions"],
        "business_rule": "Revenue only counts orders with status = 'completed'.",
    },
    {
        "id": "hist_002",
        "question": "List the top 5 customers by total completed spend.",
        "sql": (
            "SELECT c.company_name, c.industry, c.tier, "
            "ROUND(SUM(o.total_amount_usd), 2) AS total_spend_usd "
            "FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE o.status = 'completed' "
            "GROUP BY c.customer_id, c.company_name, c.industry, c.tier "
            "ORDER BY total_spend_usd DESC "
            "LIMIT 5;"
        ),
        "tables": ["customers", "orders"],
        "business_rule": "Customer spend aggregates completed orders.",
    },
    {
        "id": "hist_003",
        "question": "Which products generate the highest line-item revenue?",
        "sql": (
            "SELECT p.sku, p.product_name, p.category, "
            "SUM(oi.quantity) AS units_sold, "
            "ROUND(SUM(oi.line_total_usd), 2) AS gross_revenue_usd "
            "FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            "JOIN orders o ON oi.order_id = o.order_id "
            "WHERE o.status = 'completed' "
            "GROUP BY p.product_id, p.sku, p.product_name, p.category "
            "ORDER BY gross_revenue_usd DESC "
            "LIMIT 10;"
        ),
        "tables": ["order_items", "products", "orders"],
        "business_rule": "Product revenue excludes cancelled or pending orders.",
    },
    {
        "id": "hist_004",
        "question": "What is the average support ticket resolution time by severity?",
        "sql": (
            "SELECT severity, COUNT(*) AS ticket_count, "
            "ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours "
            "FROM support_tickets "
            "WHERE resolution_hours IS NOT NULL "
            "GROUP BY severity "
            "ORDER BY avg_resolution_hours DESC;"
        ),
        "tables": ["support_tickets"],
        "business_rule": "Exclude unresolved tickets where resolution_hours IS NULL.",
    },
    {
        "id": "hist_005",
        "question": "Compare actual completed revenue against Q1-2026 revenue targets per region.",
        "sql": (
            "WITH regional_actuals AS ("
            "  SELECT c.region_id, SUM(o.total_amount_usd) AS actual_revenue_usd "
            "  FROM orders o "
            "  JOIN customers c ON o.customer_id = c.customer_id "
            "  WHERE o.status = 'completed' AND o.order_date BETWEEN '2026-01-01' AND '2026-03-31' "
            "  GROUP BY c.region_id"
            ") "
            "SELECT r.region_name, rt.fiscal_quarter, rt.target_revenue_usd, "
            "ROUND(COALESCE(ra.actual_revenue_usd, 0), 2) AS actual_revenue_usd, "
            "ROUND(COALESCE(ra.actual_revenue_usd, 0) * 100.0 / rt.target_revenue_usd, 1) AS attainment_pct "
            "FROM revenue_targets rt "
            "JOIN regions r ON rt.region_id = r.region_id "
            "LEFT JOIN regional_actuals ra ON rt.region_id = ra.region_id "
            "WHERE rt.fiscal_quarter = 'Q1-2026' "
            "ORDER BY attainment_pct DESC;"
        ),
        "tables": ["revenue_targets", "regions", "orders", "customers"],
        "business_rule": "Attainment % = actual completed revenue / target_revenue_usd * 100.",
    },
    {
        "id": "hist_006",
        "question": "Show monthly completed revenue trend across 2026.",
        "sql": (
            "SELECT substr(order_date, 1, 7) AS order_month, "
            "COUNT(order_id) AS order_count, "
            "ROUND(SUM(total_amount_usd), 2) AS monthly_revenue_usd "
            "FROM orders "
            "WHERE status = 'completed' AND order_date >= '2026-01-01' "
            "GROUP BY substr(order_date, 1, 7) "
            "ORDER BY order_month ASC;"
        ),
        "tables": ["orders"],
        "business_rule": "Use YYYY-MM grouping via substr(order_date, 1, 7) in SQLite.",
    },
    {
        "id": "hist_007",
        "question": "Which sales representatives closed the most revenue?",
        "sql": (
            "SELECT e.full_name, r.region_name, COUNT(o.order_id) AS deals_closed, "
            "ROUND(SUM(o.total_amount_usd), 2) AS closed_revenue_usd "
            "FROM orders o "
            "JOIN employees e ON o.sales_rep_id = e.employee_id "
            "JOIN regions r ON e.region_id = r.region_id "
            "WHERE o.status = 'completed' "
            "GROUP BY e.employee_id, e.full_name, r.region_name "
            "ORDER BY closed_revenue_usd DESC;"
        ),
        "tables": ["orders", "employees", "regions"],
        "business_rule": "Sales attribution joins orders.sales_rep_id = employees.employee_id.",
    },
    {
        "id": "hist_008",
        "question": "Show open critical or high severity support tickets with customer details.",
        "sql": (
            "SELECT st.ticket_id, c.company_name, c.tier, st.severity, st.status, "
            "st.created_date, e.full_name AS assigned_engineer "
            "FROM support_tickets st "
            "JOIN customers c ON st.customer_id = c.customer_id "
            "JOIN employees e ON st.assigned_employee_id = e.employee_id "
            "WHERE st.status != 'closed' AND st.severity IN ('critical', 'high') "
            "ORDER BY st.created_date ASC;"
        ),
        "tables": ["support_tickets", "customers", "employees"],
        "business_rule": "Open tickets are those with status != 'closed'.",
    },
    {
        "id": "hist_009",
        "question": "What is the employee headcount and budget per department?",
        "sql": (
            "SELECT d.department_name, d.annual_budget_usd, "
            "COUNT(e.employee_id) AS headcount "
            "FROM departments d "
            "LEFT JOIN employees e ON d.department_id = e.department_id "
            "GROUP BY d.department_id, d.department_name, d.annual_budget_usd "
            "ORDER BY d.annual_budget_usd DESC;"
        ),
        "tables": ["departments", "employees"],
        "business_rule": "Use LEFT JOIN so departments with zero staff still appear.",
    },
    {
        "id": "hist_010",
        "question": "Break down completed revenue by customer industry and tier.",
        "sql": (
            "SELECT c.industry, c.tier, COUNT(DISTINCT c.customer_id) AS customer_count, "
            "ROUND(SUM(o.total_amount_usd), 2) AS total_revenue_usd "
            "FROM customers c "
            "JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE o.status = 'completed' "
            "GROUP BY c.industry, c.tier "
            "ORDER BY total_revenue_usd DESC;"
        ),
        "tables": ["customers", "orders"],
        "business_rule": "Segment completed orders by customers.industry and customers.tier.",
    },
]


def seed_enterprise_db(
    db_path: str | Path = "data/enterprise.db",
    historical_queries_path: str | Path = "data/historical_queries.json",
    overwrite: bool = False,
) -> Path:
    """Create and populate the enterprise SQLite warehouse and historical query log."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    hist_file = Path(historical_queries_path)
    hist_file.parent.mkdir(parents=True, exist_ok=True)

    if overwrite and db_file.exists():
        db_file.unlink()

    if not db_file.exists():
        conn = sqlite3.connect(db_file)
        try:
            conn.executescript(SCHEMA_DDL)

            conn.executemany(
                "INSERT INTO regions (region_id, region_name, country_group, currency) VALUES (?, ?, ?, ?);",
                [
                    (1, "North America", "US & Canada", "USD"),
                    (2, "EMEA", "Europe, Middle East & Africa", "EUR"),
                    (3, "APAC", "Asia-Pacific", "USD"),
                    (4, "LATAM", "Latin America", "USD"),
                ],
            )

            conn.executemany(
                "INSERT INTO departments (department_id, department_name, annual_budget_usd) VALUES (?, ?, ?);",
                [
                    (1, "Enterprise Sales", 4200000.0),
                    (2, "Cloud AI Engineering", 6800000.0),
                    (3, "Customer Reliability", 2500000.0),
                    (4, "Solutions Architecture", 3100000.0),
                ],
            )

            conn.executemany(
                "INSERT INTO employees (employee_id, full_name, email, role, department_id, region_id, hire_date) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                [
                    (101, "Maya Lin", "maya.lin@cloudcorp.io", "Enterprise Account Executive", 1, 1, "2022-03-14"),
                    (102, "Liam O'Connor", "liam.oconnor@cloudcorp.io", "Enterprise Account Executive", 1, 2, "2021-09-01"),
                    (103, "Priya Sharma", "priya.sharma@cloudcorp.io", "Strategic Account Executive", 1, 3, "2023-01-10"),
                    (104, "Carlos Mendez", "carlos.mendez@cloudcorp.io", "Regional Sales Director", 1, 4, "2022-06-20"),
                    (105, "Elena Vance", "elena.vance@cloudcorp.io", "Staff Site Reliability Engineer", 3, 1, "2021-04-12"),
                    (106, "Kenji Sato", "kenji.sato@cloudcorp.io", "Senior Support Engineer", 3, 3, "2023-07-05"),
                    (107, "Sofia Rossi", "sofia.rossi@cloudcorp.io", "Principal AI Solutions Architect", 4, 2, "2022-11-18"),
                    (108, "Marcus Bell", "marcus.bell@cloudcorp.io", "Staff ML Platform Engineer", 2, 1, "2020-08-03"),
                ],
            )

            conn.executemany(
                "INSERT INTO customers (customer_id, company_name, industry, tier, region_id, account_manager_id, signup_date) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                [
                    (1001, "Apex FinTech Global", "Financial Services", "Enterprise", 1, 101, "2023-02-15"),
                    (1002, "Helios BioLabs", "Healthcare", "Enterprise", 1, 101, "2023-08-22"),
                    (1003, "Nordic Grid Energy", "Energy", "Enterprise", 2, 102, "2022-11-10"),
                    (1004, "Kestrel Retail Group", "Retail", "Mid-Market", 2, 102, "2024-03-04"),
                    (1005, "Sakura Autonomous Systems", "Automotive", "Enterprise", 3, 103, "2023-05-19"),
                    (1006, "Indus Digital Bank", "Financial Services", "Enterprise", 3, 103, "2024-01-28"),
                    (1007, "Andes Logistics Cloud", "Logistics", "Mid-Market", 4, 104, "2024-06-11"),
                    (1008, "Meridian Media Works", "Media", "Growth", 1, 101, "2025-01-09"),
                ],
            )

            conn.executemany(
                "INSERT INTO products (product_id, sku, product_name, category, unit_price_usd, is_active) "
                "VALUES (?, ?, ?, ?, ?, ?);",
                [
                    (1, "AGY-ENT-01", "Antigravity Agent Orchestrator Enterprise", "AI Platform", 24000.0, 1),
                    (2, "RAG-VEC-02", "Enterprise Vector RAG Cluster", "Data & RAG", 18000.0, 1),
                    (3, "GPU-INF-03", "Dedicated GPU Inference Pack (A100)", "Compute", 32000.0, 1),
                    (4, "SQL-GRD-04", "SQL Governance & Guardrail Suite", "Security", 12000.0, 1),
                    (5, "OBS-TEL-05", "Continuous Model Telemetry Add-on", "Observability", 8500.0, 1),
                ],
            )

            orders_data = [
                (5001, 1001, 101, "2026-01-12", "completed", 5.0, 81700.0),
                (5002, 1002, 101, "2026-01-24", "completed", 0.0, 54000.0),
                (5003, 1003, 102, "2026-02-05", "completed", 10.0, 77400.0),
                (5004, 1005, 103, "2026-02-14", "completed", 0.0, 112000.0),
                (5005, 1006, 103, "2026-02-26", "completed", 5.0, 60800.0),
                (5006, 1004, 102, "2026-03-08", "completed", 0.0, 30000.0),
                (5007, 1007, 104, "2026-03-15", "completed", 0.0, 44500.0),
                (5008, 1001, 101, "2026-03-22", "completed", 0.0, 40500.0),
                (5009, 1008, 101, "2026-04-03", "pending", 0.0, 24000.0),
                (5010, 1005, 103, "2026-04-11", "completed", 5.0, 60800.0),
                (5011, 1003, 102, "2026-04-18", "cancelled", 0.0, 32000.0),
                (5012, 1006, 103, "2026-05-02", "completed", 0.0, 76000.0),
            ]
            conn.executemany(
                "INSERT INTO orders (order_id, customer_id, sales_rep_id, order_date, status, discount_pct, total_amount_usd) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                orders_data,
            )

            order_items_data = [
                (1, 5001, 1, 2, 24000.0, 48000.0),
                (2, 5001, 3, 1, 32000.0, 32000.0),
                (3, 5001, 5, 1, 8500.0, 8500.0),
                (4, 5002, 1, 1, 24000.0, 24000.0),
                (5, 5002, 2, 1, 18000.0, 18000.0),
                (6, 5002, 4, 1, 12000.0, 12000.0),
                (7, 5003, 1, 2, 24000.0, 48000.0),
                (8, 5003, 2, 2, 18000.0, 36000.0),
                (9, 5004, 3, 3, 32000.0, 96000.0),
                (10, 5004, 4, 1, 12000.0, 12000.0),
                (11, 5005, 3, 2, 32000.0, 64000.0),
                (12, 5006, 2, 1, 18000.0, 18000.0),
                (13, 5006, 4, 1, 12000.0, 12000.0),
                (14, 5007, 1, 1, 24000.0, 24000.0),
                (15, 5007, 4, 1, 12000.0, 12000.0),
                (16, 5007, 5, 1, 8500.0, 8500.0),
                (17, 5008, 3, 1, 32000.0, 32000.0),
                (18, 5008, 5, 1, 8500.0, 8500.0),
                (19, 5009, 1, 1, 24000.0, 24000.0),
                (20, 5010, 3, 2, 32000.0, 64000.0),
                (21, 5011, 3, 1, 32000.0, 32000.0),
                (22, 5012, 1, 2, 24000.0, 48000.0),
                (23, 5012, 2, 1, 18000.0, 18000.0),
                (24, 5012, 4, 1, 12000.0, 12000.0),
            ]
            conn.executemany(
                "INSERT INTO order_items (order_item_id, order_id, product_id, quantity, unit_price_usd, line_total_usd) "
                "VALUES (?, ?, ?, ?, ?, ?);",
                order_items_data,
            )

            conn.executemany(
                "INSERT INTO support_tickets (ticket_id, customer_id, assigned_employee_id, created_date, severity, status, resolution_hours) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                [
                    (9001, 1001, 105, "2026-01-19", "critical", "closed", 2.5),
                    (9002, 1005, 106, "2026-02-02", "high", "closed", 6.0),
                    (9003, 1003, 105, "2026-02-18", "medium", "closed", 14.5),
                    (9004, 1006, 106, "2026-03-04", "critical", "in_progress", None),
                    (9005, 1002, 105, "2026-03-11", "high", "open", None),
                    (9006, 1004, 106, "2026-03-20", "low", "closed", 28.0),
                    (9007, 1007, 105, "2026-04-07", "medium", "closed", 11.2),
                    (9008, 1001, 106, "2026-04-15", "high", "closed", 4.8),
                ],
            )

            conn.executemany(
                "INSERT INTO revenue_targets (target_id, region_id, fiscal_quarter, target_revenue_usd) "
                "VALUES (?, ?, ?, ?);",
                [
                    (1, 1, "Q1-2026", 160000.0),
                    (2, 2, "Q1-2026", 120000.0),
                    (3, 3, "Q1-2026", 150000.0),
                    (4, 4, "Q1-2026", 50000.0),
                    (5, 1, "Q2-2026", 180000.0),
                    (6, 2, "Q2-2026", 135000.0),
                    (7, 3, "Q2-2026", 170000.0),
                    (8, 4, "Q2-2026", 60000.0),
                ],
            )

            conn.commit()
        finally:
            conn.close()

    if overwrite or not hist_file.exists():
        hist_file.write_text(
            json.dumps(HISTORICAL_FEW_SHOT_QUERIES, indent=2), encoding="utf-8"
        )

    return db_file


if __name__ == "__main__":
    path = seed_enterprise_db(overwrite=True)
    print(f"Seeded enterprise database at {path}")
