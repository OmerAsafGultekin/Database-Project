from typing import Any

import pandas as pd

from src.db import db_connection

JOINED_CUSTOMER_SQL = """
    SELECT
        c.customer_id,
        c.gender,
        c.senior_citizen,
        c.partner,
        c.dependents,
        s.tenure,
        s.phone_service,
        s.multiple_lines,
        s.internet_service,
        s.online_security,
        s.online_backup,
        s.device_protection,
        s.tech_support,
        s.streaming_tv,
        s.streaming_movies,
        s.contract,
        s.paperless_billing,
        s.payment_method,
        s.monthly_charges::float8 AS monthly_charges,
        s.total_charges::float8 AS total_charges,
        s.churn
    FROM customers c
    INNER JOIN service_usage s ON c.customer_id = s.customer_id
"""


def _query_df(sql: str, params: tuple[Any, ...] | None = None) -> pd.DataFrame:
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            columns = [desc.name for desc in cur.description]
    return pd.DataFrame(rows, columns=columns)


def fetch_training_dataframe() -> pd.DataFrame:
    return _query_df(JOINED_CUSTOMER_SQL + " ORDER BY c.customer_id;")


def fetch_customer_by_id(customer_id: str) -> pd.DataFrame:
    sql = JOINED_CUSTOMER_SQL + " WHERE c.customer_id = %s;"
    return _query_df(sql, (customer_id,))


def fetch_dataset_preview(limit: int = 50) -> pd.DataFrame:
    sql = JOINED_CUSTOMER_SQL + " ORDER BY c.customer_id LIMIT %s;"
    return _query_df(sql, (limit,))


def fetch_table_counts() -> dict[str, int]:
    tables = ("customers", "service_usage", "model_runs", "churn_predictions")
    counts: dict[str, int] = {}
    with db_connection() as conn:
        with conn.cursor() as cur:
            for table in tables:
                cur.execute(f"SELECT COUNT(*) FROM {table};")
                counts[table] = int(cur.fetchone()[0])
    return counts


def fetch_model_runs(limit: int = 20) -> pd.DataFrame:
    sql = """
        SELECT
            run_id,
            model_name,
            accuracy::float8 AS accuracy,
            precision_score::float8 AS precision_score,
            recall_score::float8 AS recall_score,
            f1_score::float8 AS f1_score,
            training_time_sec::float8 AS training_time_sec,
            train_rows,
            test_rows,
            trained_at
        FROM model_runs
        ORDER BY trained_at DESC, run_id DESC
        LIMIT %s;
    """
    return _query_df(sql, (limit,))


def fetch_high_risk_customers(min_prob: float = 0.5, limit: int = 100) -> pd.DataFrame:
    sql = """
        WITH latest_predictions AS (
            SELECT DISTINCT ON (customer_id)
                prediction_id,
                customer_id,
                run_id,
                churn_probability,
                predicted_churn,
                risk_level,
                predicted_at
            FROM churn_predictions
            ORDER BY customer_id, predicted_at DESC, prediction_id DESC
        )
        SELECT
            p.prediction_id,
            p.customer_id,
            c.gender,
            s.tenure,
            s.contract,
            s.monthly_charges::float8 AS monthly_charges,
            p.churn_probability::float8 AS churn_probability,
            p.predicted_churn,
            p.risk_level,
            m.model_name,
            p.predicted_at
        FROM latest_predictions p
        INNER JOIN customers c ON p.customer_id = c.customer_id
        INNER JOIN service_usage s ON p.customer_id = s.customer_id
        LEFT JOIN model_runs m ON p.run_id = m.run_id
        WHERE p.churn_probability >= %s
        ORDER BY p.churn_probability DESC, p.predicted_at DESC
        LIMIT %s;
    """
    return _query_df(sql, (min_prob, limit))
