import time
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from src.db import db_connection
from src.preprocess import build_preprocessor, prepare_training_data


def _get_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
    }


def _save_model_run(metrics: dict[str, Any]) -> int:
    sql = """
        INSERT INTO model_runs (
            model_name, accuracy, precision_score, recall_score,
            f1_score, training_time_sec, train_rows, test_rows
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING run_id;
    """
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    metrics["model_name"],
                    metrics["accuracy"],
                    metrics["precision_score"],
                    metrics["recall_score"],
                    metrics["f1_score"],
                    metrics["training_time_sec"],
                    metrics["train_rows"],
                    metrics["test_rows"],
                ),
            )
            return int(cur.fetchone()[0])


def train_and_evaluate(
    test_size: float = 0.2,
    random_state: int = 42,
    persist: bool = True,
) -> list[dict[str, Any]]:
    X_train, X_test, y_train, y_test = prepare_training_data(
        test_size=test_size, random_state=random_state
    )
    results: list[dict[str, Any]] = []

    for model_name, estimator in _get_models(random_state=random_state).items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ])

        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        elapsed = time.perf_counter() - start

        metrics: dict[str, Any] = {
            "model_name": model_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_score": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall_score": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "training_time_sec": round(float(elapsed), 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }

        if persist:
            metrics["run_id"] = _save_model_run(metrics)
        else:
            metrics["run_id"] = None

        metrics["pipeline"] = pipeline
        results.append(metrics)

    return results


if __name__ == "__main__":
    runs = train_and_evaluate()
    for r in runs:
        print(
            f"[run_id={r['run_id']}] {r['model_name']}: "
            f"acc={r['accuracy']:.4f}, prec={r['precision_score']:.4f}, "
            f"rec={r['recall_score']:.4f}, f1={r['f1_score']:.4f}, "
            f"time={r['training_time_sec']:.4f}s"
        )
