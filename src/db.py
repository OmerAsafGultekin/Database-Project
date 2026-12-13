from contextlib import contextmanager
import os
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
import psycopg

load_dotenv()

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_dsn() -> str:
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    dbname = os.getenv("POSTGRES_DB", "churn_db")
    user = os.getenv("POSTGRES_USER", "churn_user")
    password = os.getenv("POSTGRES_PASSWORD", "churn_pass")
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"


def get_connection() -> psycopg.Connection:
    return psycopg.connect(get_dsn())


@contextmanager
def db_connection() -> Iterator[psycopg.Connection]:
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema(schema_path: Path = SCHEMA_PATH) -> None:
    sql = schema_path.read_text(encoding="utf-8")
    with db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)


def check_connection() -> bool:
    try:
        with db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                row = cur.fetchone()
                return bool(row and row[0] == 1)
    except psycopg.Error:
        return False
