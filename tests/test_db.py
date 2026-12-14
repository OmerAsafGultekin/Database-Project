from src.db import check_connection
from src.queries import (
    fetch_customer_by_id,
    fetch_dataset_preview,
    fetch_table_counts,
    fetch_training_dataframe,
)


def test_database_connection():
    assert check_connection() is True


def test_table_counts():
    counts = fetch_table_counts()
    assert set(counts.keys()) == {"customers", "service_usage", "model_runs", "churn_predictions"}
    assert counts["customers"] == 7043
    assert counts["service_usage"] == 7043


def test_fetch_training_dataframe():
    df = fetch_training_dataframe()
    assert len(df) == 7043
    assert "customer_id" in df.columns
    assert "churn" in df.columns
    assert df["churn"].isna().sum() == 0
    assert df["total_charges"].isna().sum() == 11


def test_fetch_customer_by_id():
    preview = fetch_dataset_preview(limit=1)
    assert len(preview) == 1
    cid = preview.iloc[0]["customer_id"]
    found = fetch_customer_by_id(cid)
    assert len(found) == 1
    assert found.iloc[0]["customer_id"] == cid

    missing = fetch_customer_by_id("NONEXISTENT-ID-0000")
    assert len(missing) == 0
