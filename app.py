import pandas as pd
import streamlit as st

from src.benchmark import run_benchmark
from src.db import check_connection
from src.ingest import ingest_dataset
from src.predict import get_high_risk_report, predict_batch, predict_customer
from src.queries import (
    fetch_dataset_preview,
    fetch_model_runs,
    fetch_table_counts,
    fetch_training_dataframe,
)
from src.train import train_and_evaluate

st.set_page_config(
    page_title="Customer Churn Decision Support",
    layout="wide",
)

st.title("PostgreSQL-Integrated Customer Churn Prediction & Decision Support")

with st.sidebar:
    st.header("System Status")
    db_ok = check_connection()
    if db_ok:
        st.success("PostgreSQL 16: Connected")
        counts = fetch_table_counts()
        for table_name, row_count in counts.items():
            st.metric(table_name, f"{row_count:,}")
    else:
        st.error("PostgreSQL 16: Disconnected")
        st.stop()

    st.divider()
    if st.button("Re-run Dataset Ingestion"):
        with st.spinner("Ingesting Telco dataset into PostgreSQL..."):
            c_count, u_count = ingest_dataset()
        st.success(f"Synced {c_count} customers and {u_count} service_usage rows.")
        st.rerun()

has_data = counts.get("customers", 0) > 0 and counts.get("service_usage", 0) > 0

tab_explorer, tab_train, tab_predict, tab_risk, tab_bench = st.tabs([
    "DB Explorer",
    "Train & Metrics",
    "Predict & Write-Back",
    "High-Risk Customers",
    "SQL vs JSONB Benchmark",
])

with tab_explorer:
    st.subheader("Joined Customer & Service Usage Explorer")
    if not has_data:
        st.warning("No customer records found in PostgreSQL. Click 'Re-run Dataset Ingestion' in the sidebar.")
    else:
        preview_limit = st.slider("Preview rows", min_value=10, max_value=200, value=50, step=10)
        preview_df = fetch_dataset_preview(limit=preview_limit)
        st.dataframe(preview_df, width="stretch")

        full_df = fetch_training_dataframe()
        if not full_df.empty:
            col1, col2 = st.columns(2)
            with col1:
                st.caption("Churn Distribution")
                churn_counts = full_df["churn"].value_counts().rename(index={True: "Churned", False: "Retained"})
                st.bar_chart(churn_counts)
            with col2:
                st.caption("Churn Rate by Contract Type")
                contract_churn = full_df.groupby("contract")["churn"].mean().sort_values(ascending=False)
                st.bar_chart(contract_churn)

with tab_train:
    st.subheader("Model Training & PostgreSQL Run History")
    if not has_data:
        st.warning("Ingest dataset into PostgreSQL before training models.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            test_size = st.slider("Test split ratio", min_value=0.15, max_value=0.35, value=0.20, step=0.05)
        with col_b:
            random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

        if st.button("Train Models & Persist to PostgreSQL", type="primary"):
            with st.spinner("Querying PostgreSQL and training models..."):
                runs = train_and_evaluate(test_size=float(test_size), random_state=int(random_state), persist=True)
                st.session_state["trained_runs"] = runs
            st.success(f"Completed training for {len(runs)} models and saved metrics to model_runs.")

        if "trained_runs" in st.session_state:
            st.markdown("**Latest Session Results**")
            display_cols = [
                "run_id", "model_name", "accuracy", "precision_score",
                "recall_score", "f1_score", "training_time_sec", "train_rows", "test_rows",
            ]
            latest_df = pd.DataFrame([{k: r[k] for k in display_cols} for r in st.session_state["trained_runs"]])
            st.dataframe(latest_df, width="stretch")

        st.markdown("**Persisted `model_runs` History (from PostgreSQL)**")
        history_df = fetch_model_runs(limit=20)
        if history_df.empty:
            st.info("No model runs recorded yet. Click 'Train Models & Persist to PostgreSQL' above.")
        else:
            st.dataframe(history_df, width="stretch")

with tab_predict:
    st.subheader("Single & Batch Churn Prediction with PostgreSQL Write-Back")
    if not has_data:
        st.warning("Ingest dataset into PostgreSQL before running predictions.")
    else:
        sample_ids = fetch_dataset_preview(limit=100)["customer_id"].tolist()
        model_choice = st.selectbox("Model selection", ["Auto (Best F1)", "LogisticRegression", "RandomForestClassifier"])

        def _resolve_pipeline():
            runs = st.session_state.get("trained_runs")
            if not runs:
                runs = train_and_evaluate(persist=True)
                st.session_state["trained_runs"] = runs
            if model_choice == "Auto (Best F1)":
                return max(runs, key=lambda r: r["f1_score"])
            for r in runs:
                if r["model_name"] == model_choice:
                    return r
            return runs[0]

        col_single, col_batch = st.columns(2)
        with col_single:
            st.markdown("**Single Customer Prediction**")
            selected_id = st.selectbox("Pick a sample customer_id", sample_ids) if sample_ids else ""
            manual_id = st.text_input("Or enter customer_id manually", value=selected_id)
            if st.button("Predict Customer & Save to DB"):
                target_id = manual_id.strip()
                if not target_id or len(target_id) > 20:
                    st.warning("Please enter a valid customer_id (1-20 characters).")
                else:
                    try:
                        chosen = _resolve_pipeline()
                        result = predict_customer(
                            target_id,
                            pipeline=chosen["pipeline"],
                            run_id=chosen["run_id"],
                        )
                        st.success(f"Saved prediction_id={result['prediction_id']} to churn_predictions.")
                        st.json(result)
                    except ValueError as exc:
                        st.error(str(exc))

        with col_batch:
            st.markdown("**Batch Prediction**")
            max_rows = max(10, counts.get("customers", 7043))
            default_batch = min(500, max_rows)
            batch_limit = st.number_input(
                "Customers to score",
                min_value=10,
                max_value=max_rows,
                value=default_batch,
                step=50,
            )
            if st.button("Run Batch Prediction & Save to DB"):
                with st.spinner("Scoring customers and writing back to PostgreSQL..."):
                    chosen = _resolve_pipeline()
                    saved_count = predict_batch(
                        limit=int(batch_limit),
                        pipeline=chosen["pipeline"],
                        run_id=chosen["run_id"],
                    )
                st.success(f"Wrote {saved_count} predictions to churn_predictions (run_id={chosen['run_id']}).")

with tab_risk:
    st.subheader("High-Risk Customers (Latest Prediction per Customer from PostgreSQL)")
    col_p, col_l = st.columns(2)
    with col_p:
        min_prob = st.slider("Minimum churn probability", min_value=0.50, max_value=0.95, value=0.70, step=0.05)
    with col_l:
        risk_limit = st.slider("Max records", min_value=10, max_value=500, value=100, step=10)

    risk_df = get_high_risk_report(min_prob=float(min_prob), limit=int(risk_limit))
    if risk_df.empty:
        st.info("No predictions match the selected threshold. Run predictions in the 'Predict & Write-Back' tab first.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("High-Risk Customers", len(risk_df))
        m2.metric("Avg Monthly Charges", f"${risk_df['monthly_charges'].mean():.2f}")
        m3.metric("Avg Tenure (months)", f"{risk_df['tenure'].mean():.1f}")
        st.dataframe(risk_df, width="stretch")

with tab_bench:
    st.subheader("Data Structure Benchmark: Normalized 3NF SQL JOIN vs JSONB Document")
    if not has_data:
        st.warning("Ingest dataset into PostgreSQL before running the benchmark.")
    else:
        iterations = st.slider("Benchmark iterations", min_value=2, max_value=10, value=5, step=1)
        if st.button("Run Benchmark"):
            with st.spinner("Running PostgreSQL retrieval and storage benchmark..."):
                bench_results = run_benchmark(iterations=int(iterations))
                st.session_state["bench_results"] = bench_results

        if "bench_results" in st.session_state:
            bench_df = pd.DataFrame(st.session_state["bench_results"])
            st.dataframe(bench_df, width="stretch")
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Mean Retrieval Latency (ms)")
                st.bar_chart(bench_df.set_index("structure")["mean_ms"])
            with c2:
                st.caption("PostgreSQL Relation Size (KB)")
                st.bar_chart(bench_df.set_index("structure")["storage_kb"])
