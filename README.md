# PostgreSQL-Integrated Customer Churn Prediction & Decision Support System

**Author:** Ömer Asaf Gültekin (230408035)  
**Repository:** https://github.com/OmerAsafGultekin/Database-Project

A two-way database and machine learning integration project built with PostgreSQL 16, Python 3.12 (`psycopg3`, `pandas`, `scikit-learn`), and Streamlit. Customer and service records are stored in a normalized 3NF PostgreSQL schema, queried directly via SQL for preprocessing and model training (never reading CSV files during ML), and model evaluation runs and churn predictions are written back to PostgreSQL for decision support.

## Architecture & Data Flow

- **Database:** PostgreSQL 16 (`churn_postgres`) with 4 normalized tables: `customers`, `service_usage`, `model_runs`, and `churn_predictions` ([src/schema.sql](src/schema.sql)).
- **Two-Way Flow:**
  1. `src/ingest.py` downloads the IBM Telco Customer Churn CSV (if missing in `data/`) and upserts `7,043` records into `customers` and `service_usage`.
  2. `src/queries.py` retrieves joined feature sets via parameterized SQL queries.
  3. `src/preprocess.py` & `src/train.py` train `LogisticRegression` and `RandomForestClassifier` and log metrics into `model_runs`.
  4. `src/predict.py` scores single customers or batches and writes probabilities and risk levels (`Low`, `Medium`, `High`) into `churn_predictions`.
  5. `app.py` (Streamlit) reads live tables, training history, and high-risk customers back from PostgreSQL.

## Project Structure

```
.
├── app.py                  # Streamlit decision support dashboard
├── data/                   # Raw dataset storage (downloaded on demand)
├── src/
│   ├── db.py               # PostgreSQL connection and schema initialization
│   ├── schema.sql          # 3NF DDL, constraints, and indexes
│   ├── ingest.py           # Dataset downloader & idempotent upsert
│   ├── queries.py          # Parameterized SQL query layer
│   ├── preprocess.py       # Cleaning, median imputation, scaling, encoding
│   ├── train.py            # Model training & model_runs persistence
│   ├── predict.py          # Single/batch prediction & churn_predictions write-back
│   └── benchmark.py        # Relational 3NF JOIN vs JSONB benchmark
├── tests/
│   ├── test_db.py          # Database & SQL query smoke tests
│   └── test_ml.py          # ML pipeline, write-back, and benchmark tests
├── .env.example            # PostgreSQL connection template
├── docker-compose.yml      # PostgreSQL 16 Alpine container
└── requirements.txt        # Python dependencies
```

## Quick Start

1. Configure environment variables and start PostgreSQL 16:

```bash
cp .env.example .env
docker compose up -d --wait
```

2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3. Ingest dataset, train models, generate predictions, and run tests:

```bash
python -m src.ingest
python -m src.train
python -m src.predict
python -m src.benchmark
python -m pytest -v
```

4. Launch the Streamlit UI:

```bash
streamlit run app.py
```

## Measured Results

| Model | Accuracy | Precision | Recall | F1-Score | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LogisticRegression` | 0.7935 | 0.6352 | 0.5214 | 0.5727 | 0.0678 |
| `RandomForestClassifier` | 0.7935 | 0.6446 | 0.4947 | 0.5598 | 0.5567 |

| Benchmark (7,043 rows, 5 runs) | Mean Latency (ms) | Peak Memory (KB) | PostgreSQL Size (KB) |
| --- | ---: | ---: | ---: |
| Relational 3NF JOIN | 156.88 | 7,664.7 | 2,512.0 |
| JSONB Document | 148.08 | 7,490.3 | 4,848.0 |
