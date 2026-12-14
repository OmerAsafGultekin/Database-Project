from typing import Any

from sklearn.pipeline import Pipeline

from src.db import db_connection
from src.preprocess import clean_features
from src.queries import (
    fetch_customer_by_id,
    fetch_dataset_preview,
    fetch_high_risk_customers,
    fetch_training_dataframe,
)
from src.train import train_and_evaluate


def classify_risk(probability: float) -> str:
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def select_best_run(model_name: str | None = None) -> dict[str, Any]:
    runs = train_and_evaluate(persist=True)
    if model_name:
        for run in runs:
            if run["model_name"] == model_name:
                return run
        raise ValueError(f"Unknown model name: {model_name}")
    return max(runs, key=lambda r: r["f1_score"])


def _insert_prediction(
    customer_id: str,
    run_id: int | None,
    probability: float,
    predicted_churn: bool,
    risk_level: str,
) -> int:
    sql = """
        INSERT INTO churn_predictions (
            customer_id, run_id, churn_probability, predicted_churn, risk_level
        )
        VALUES (%s, %s, %s, %s, %s)
        RETURNING prediction_id;
    """
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (customer_id, run_id, round(probability, 4), predicted_churn, risk_level),
            )
            return int(cur.fetchone()[0])


def predict_customer(
    customer_id: str,
    pipeline: Pipeline | None = None,
    run_id: int | None = None,
) -> dict[str, Any]:
    df = fetch_customer_by_id(customer_id)
    if df.empty:
        raise ValueError(f"Customer not found in database: {customer_id}")

    if pipeline is None:
        best = select_best_run()
        pipeline = best["pipeline"]
        run_id = best["run_id"]

    X = clean_features(df)
    prob = float(pipeline.predict_proba(X)[0, 1])
    predicted_churn = prob >= 0.5
    risk_level = classify_risk(prob)
    prediction_id = _insert_prediction(customer_id, run_id, prob, predicted_churn, risk_level)

    return {
        "prediction_id": prediction_id,
        "customer_id": customer_id,
        "run_id": run_id,
        "churn_probability": round(prob, 4),
        "predicted_churn": predicted_churn,
        "risk_level": risk_level,
    }


def predict_batch(
    limit: int | None = 500,
    pipeline: Pipeline | None = None,
    run_id: int | None = None,
) -> int:
    df = fetch_training_dataframe() if limit is None else fetch_dataset_preview(limit=limit)
    if df.empty:
        return 0

    if pipeline is None:
        best = select_best_run()
        pipeline = best["pipeline"]
        run_id = best["run_id"]

    X = clean_features(df)
    probs = pipeline.predict_proba(X)[:, 1]

    rows = []
    for cid, prob in zip(df["customer_id"], probs):
        p = float(prob)
        rows.append((cid, run_id, round(p, 4), p >= 0.5, classify_risk(p)))

    sql = """
        INSERT INTO churn_predictions (
            customer_id, run_id, churn_probability, predicted_churn, risk_level
        )
        VALUES (%s, %s, %s, %s, %s);
    """
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, rows)

    return len(rows)


def get_high_risk_report(min_prob: float = 0.7, limit: int = 50):
    return fetch_high_risk_customers(min_prob=min_prob, limit=limit)


if __name__ == "__main__":
    best = select_best_run()
    saved = predict_batch(limit=500, pipeline=best["pipeline"], run_id=best["run_id"])
    high_risk = get_high_risk_report(min_prob=0.7, limit=5)
    print(f"Saved {saved} predictions for run_id={best['run_id']} ({best['model_name']})")
    print("Top high-risk customers from DB:")
    print(high_risk[["customer_id", "tenure", "contract", "churn_probability", "risk_level"]].to_string(index=False))
