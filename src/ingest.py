import csv
from decimal import Decimal
from pathlib import Path
import urllib.request

from src.db import db_connection, init_schema

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "Telco-Customer-Churn.csv"


def ensure_dataset(csv_path: Path = DEFAULT_CSV_PATH) -> Path:
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATASET_URL, csv_path)
    return csv_path


def _parse_yes_no(value: str) -> bool:
    return value.strip().lower() == "yes"


def _parse_total_charges(value: str) -> Decimal | None:
    # TotalCharges has whitespace for tenure=0 customers
    cleaned = value.strip()
    return Decimal(cleaned) if cleaned else None


def ingest_dataset(csv_path: Path = DEFAULT_CSV_PATH) -> tuple[int, int]:
    path = ensure_dataset(csv_path)
    init_schema()

    customer_rows = []
    usage_rows = []

    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            customer_id = row["customerID"].strip()
            customer_rows.append((
                customer_id,
                row["gender"].strip(),
                row["SeniorCitizen"].strip() == "1",
                _parse_yes_no(row["Partner"]),
                _parse_yes_no(row["Dependents"]),
            ))
            usage_rows.append((
                customer_id,
                int(row["tenure"]),
                _parse_yes_no(row["PhoneService"]),
                row["MultipleLines"].strip(),
                row["InternetService"].strip(),
                row["OnlineSecurity"].strip(),
                row["OnlineBackup"].strip(),
                row["DeviceProtection"].strip(),
                row["TechSupport"].strip(),
                row["StreamingTV"].strip(),
                row["StreamingMovies"].strip(),
                row["Contract"].strip(),
                _parse_yes_no(row["PaperlessBilling"]),
                row["PaymentMethod"].strip(),
                Decimal(row["MonthlyCharges"].strip()),
                _parse_total_charges(row["TotalCharges"]),
                _parse_yes_no(row["Churn"]),
            ))

    customer_sql = """
        INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (customer_id) DO UPDATE SET
            gender = EXCLUDED.gender,
            senior_citizen = EXCLUDED.senior_citizen,
            partner = EXCLUDED.partner,
            dependents = EXCLUDED.dependents;
    """

    usage_sql = """
        INSERT INTO service_usage (
            customer_id, tenure, phone_service, multiple_lines, internet_service,
            online_security, online_backup, device_protection, tech_support,
            streaming_tv, streaming_movies, contract, paperless_billing,
            payment_method, monthly_charges, total_charges, churn
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (customer_id) DO UPDATE SET
            tenure = EXCLUDED.tenure,
            phone_service = EXCLUDED.phone_service,
            multiple_lines = EXCLUDED.multiple_lines,
            internet_service = EXCLUDED.internet_service,
            online_security = EXCLUDED.online_security,
            online_backup = EXCLUDED.online_backup,
            device_protection = EXCLUDED.device_protection,
            tech_support = EXCLUDED.tech_support,
            streaming_tv = EXCLUDED.streaming_tv,
            streaming_movies = EXCLUDED.streaming_movies,
            contract = EXCLUDED.contract,
            paperless_billing = EXCLUDED.paperless_billing,
            payment_method = EXCLUDED.payment_method,
            monthly_charges = EXCLUDED.monthly_charges,
            total_charges = EXCLUDED.total_charges,
            churn = EXCLUDED.churn;
    """

    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(customer_sql, customer_rows)
            cur.executemany(usage_sql, usage_rows)
            cur.execute("SELECT COUNT(*) FROM customers;")
            customers_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM service_usage;")
            usage_count = cur.fetchone()[0]

    return customers_count, usage_count


if __name__ == "__main__":
    c_count, u_count = ingest_dataset()
    print(f"Ingested into PostgreSQL -> customers: {c_count}, service_usage: {u_count}")
