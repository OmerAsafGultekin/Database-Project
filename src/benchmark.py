import statistics
import time
import tracemalloc
from typing import Any

import pandas as pd

from src.db import db_connection
from src.queries import JOINED_CUSTOMER_SQL

CREATE_JSONB_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS benchmark_jsonb_docs (
        doc_id SERIAL PRIMARY KEY,
        customer_id VARCHAR(20) UNIQUE NOT NULL,
        payload JSONB NOT NULL
    );
"""

POPULATE_JSONB_SQL = """
    INSERT INTO benchmark_jsonb_docs (customer_id, payload)
    SELECT
        c.customer_id,
        jsonb_build_object(
            'customer_id', c.customer_id,
            'gender', c.gender,
            'senior_citizen', c.senior_citizen,
            'partner', c.partner,
            'dependents', c.dependents,
            'tenure', s.tenure,
            'phone_service', s.phone_service,
            'multiple_lines', s.multiple_lines,
            'internet_service', s.internet_service,
            'online_security', s.online_security,
            'online_backup', s.online_backup,
            'device_protection', s.device_protection,
            'tech_support', s.tech_support,
            'streaming_tv', s.streaming_tv,
            'streaming_movies', s.streaming_movies,
            'contract', s.contract,
            'paperless_billing', s.paperless_billing,
            'payment_method', s.payment_method,
            'monthly_charges', s.monthly_charges,
            'total_charges', s.total_charges,
            'churn', s.churn
        )
    FROM customers c
    INNER JOIN service_usage s ON c.customer_id = s.customer_id
    ON CONFLICT (customer_id) DO NOTHING;
"""

JSONB_RETRIEVAL_SQL = """
    SELECT
        payload->>'customer_id' AS customer_id,
        payload->>'gender' AS gender,
        (payload->>'senior_citizen')::boolean AS senior_citizen,
        (payload->>'partner')::boolean AS partner,
        (payload->>'dependents')::boolean AS dependents,
        (payload->>'tenure')::integer AS tenure,
        (payload->>'phone_service')::boolean AS phone_service,
        payload->>'multiple_lines' AS multiple_lines,
        payload->>'internet_service' AS internet_service,
        payload->>'online_security' AS online_security,
        payload->>'online_backup' AS online_backup,
        payload->>'device_protection' AS device_protection,
        payload->>'tech_support' AS tech_support,
        payload->>'streaming_tv' AS streaming_tv,
        payload->>'streaming_movies' AS streaming_movies,
        payload->>'contract' AS contract,
        (payload->>'paperless_billing')::boolean AS paperless_billing,
        payload->>'payment_method' AS payment_method,
        (payload->>'monthly_charges')::float8 AS monthly_charges,
        (payload->>'total_charges')::float8 AS total_charges,
        (payload->>'churn')::boolean AS churn
    FROM benchmark_jsonb_docs
    ORDER BY customer_id;
"""


def _measure_query(sql: str, iterations: int) -> dict[str, Any]:
    latencies_ms: list[float] = []
    peak_kb = 0.0
    row_count = 0

    for _ in range(iterations):
        tracemalloc.start()
        start = time.perf_counter()
        with db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
                cols = [desc.name for desc in cur.description]
        df = pd.DataFrame(rows, columns=cols)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.append(elapsed_ms)
        peak_kb = max(peak_kb, peak_bytes / 1024.0)
        row_count = len(df)

    return {
        "row_count": row_count,
        "mean_ms": round(statistics.mean(latencies_ms), 2),
        "min_ms": round(min(latencies_ms), 2),
        "peak_memory_kb": round(peak_kb, 1),
    }


def _relation_size_kb(table_names: tuple[str, ...]) -> float:
    total_bytes = 0
    with db_connection() as conn:
        with conn.cursor() as cur:
            for name in table_names:
                cur.execute("SELECT pg_total_relation_size(%s);", (name,))
                total_bytes += int(cur.fetchone()[0])
    return round(total_bytes / 1024.0, 1)


def run_benchmark(iterations: int = 5) -> list[dict[str, Any]]:
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(CREATE_JSONB_TABLE_SQL)
            cur.execute(POPULATE_JSONB_SQL)

    try:
        relational_stats = _measure_query(
            JOINED_CUSTOMER_SQL + " ORDER BY c.customer_id;", iterations
        )
        relational_stats["structure"] = "Relational 3NF JOIN"
        relational_stats["storage_kb"] = _relation_size_kb(("customers", "service_usage"))

        jsonb_stats = _measure_query(JSONB_RETRIEVAL_SQL, iterations)
        jsonb_stats["structure"] = "JSONB Document"
        jsonb_stats["storage_kb"] = _relation_size_kb(("benchmark_jsonb_docs",))
    finally:
        with db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS benchmark_jsonb_docs;")

    return [relational_stats, jsonb_stats]


if __name__ == "__main__":
    results = run_benchmark(iterations=5)
    print(pd.DataFrame(results).to_string(index=False))
