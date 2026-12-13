# PostgreSQL-Integrated Customer Churn Prediction & Decision Support System

Author: Ömer Asaf Gültekin (230408035)

A two-way database and machine learning integration project built with PostgreSQL 16, scikit-learn, and Streamlit. Customer and service records are stored in a normalized 3NF PostgreSQL schema, queried directly via SQL for preprocessing and model training (without reading CSV files during ML), and model runs and churn predictions are written back to PostgreSQL for decision support.

## Project Structure

```
.
├── data/               # Raw dataset storage (downloaded on demand)
├── docs/               # Technical report, architecture notes, Medium draft
│   └── diagrams/       # Mermaid source files and exported SVG/PNG diagrams
├── src/                # Database schema, ingestion, SQL queries, ML pipeline
├── tests/              # Database and ML pipeline tests
├── .env.example        # PostgreSQL connection template
├── docker-compose.yml  # PostgreSQL 16 container setup
└── requirements.txt    # Python dependencies
```

## Quick Start

1. Copy the environment template and start PostgreSQL 16:

```bash
cp .env.example .env
docker compose up -d
```

2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
