from src.benchmark import run_benchmark
from src.predict import classify_risk, predict_customer
from src.preprocess import prepare_training_data
from src.queries import fetch_dataset_preview
from src.train import train_and_evaluate


def test_prepare_training_data_shapes():
    X_train, X_test, y_train, y_test = prepare_training_data(test_size=0.2, random_state=42)
    assert len(X_train) + len(X_test) == 7043
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_train_and_evaluate_models():
    runs = train_and_evaluate(persist=False)
    names = {r["model_name"] for r in runs}
    assert names == {"LogisticRegression", "RandomForestClassifier"}
    for run in runs:
        assert 0.5 <= run["accuracy"] <= 1.0
        assert 0.0 <= run["precision_score"] <= 1.0
        assert 0.0 <= run["recall_score"] <= 1.0
        assert 0.0 <= run["f1_score"] <= 1.0
        assert run["training_time_sec"] > 0


def test_classify_risk():
    assert classify_risk(0.85) == "High"
    assert classify_risk(0.55) == "Medium"
    assert classify_risk(0.15) == "Low"


def test_predict_customer_writeback():
    runs = train_and_evaluate(persist=True)
    best = max(runs, key=lambda r: r["f1_score"])
    cid = fetch_dataset_preview(limit=1).iloc[0]["customer_id"]

    result = predict_customer(cid, pipeline=best["pipeline"], run_id=best["run_id"])
    assert result["customer_id"] == cid
    assert result["prediction_id"] > 0
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_level"] in {"Low", "Medium", "High"}


def test_benchmark_relational_vs_jsonb():
    results = run_benchmark(iterations=2)
    assert len(results) == 2
    structures = {r["structure"] for r in results}
    assert structures == {"Relational 3NF JOIN", "JSONB Document"}
    for row in results:
        assert row["row_count"] == 7043
        assert row["mean_ms"] > 0
        assert row["storage_kb"] > 0
