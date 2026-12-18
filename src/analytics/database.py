"""Module 5: PostgreSQL loader and SQL analytics runner.

Connection credentials are read strictly from environment variables (or `.env`),
never hardcoded into source code. When PostgreSQL has not been configured yet,
`load_analytics_bundle()` transparently loads the real processed Parquet file
into an in-memory SQLite engine so the exact same SQL queries power the
Streamlit dashboard without fabricating any numbers.
"""

import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import pandas as pd
from sqlalchemy import URL, Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from src.analytics.sql_queries import ANALYTICS_QUERIES, POSTGRES_DDL_STATEMENTS

logger = logging.getLogger(__name__)


def get_postgres_url() -> URL | None:
    """Build a SQLAlchemy PostgreSQL URL from environment variables / `.env`.

    Returns None when DB_PASSWORD (or DB_NAME/DB_USER) is not configured yet.
    """
    load_dotenv(override=False)
    host = os.getenv("DB_HOST", "localhost")
    port_str = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME")
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")

    if not db_name or not db_user or not db_password or db_password == "your_password_here":
        return None

    return URL.create(
        drivername="postgresql+psycopg2",
        username=db_user,
        password=db_password,
        host=host,
        port=int(port_str),
        database=db_name,
    )


def create_postgres_engine() -> Engine | None:
    """Create a SQLAlchemy engine for PostgreSQL if credentials are configured."""
    url = get_postgres_url()
    if url is None:
        return None
    return create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 5})


def check_connection(engine: Engine) -> bool:
    """Verify a SQLAlchemy engine can execute a trivial SELECT 1 query."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError as exc:
        logger.warning("Database connection failed: %s", exc)
        return False


def load_processed_to_postgres(
    processed_path: Path | str,
    engine: Engine,
    agg_dir: Path | str | None = None,
    chunksize: int = 5000,
) -> dict[str, int]:
    """Load processed impression Parquet and optional summary tables into PostgreSQL."""
    parquet_path = Path(processed_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Processed Parquet file not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    loaded_counts: dict[str, int] = {}

    with engine.begin() as conn:
        for stmt in POSTGRES_DDL_STATEMENTS:
            conn.execute(text(stmt))

    # Replace contents cleanly for reproducible reloads.
    df.to_sql(
        name="impressions",
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=chunksize,
        method="multi",
    )
    loaded_counts["impressions"] = len(df)

    # Recreate helpful analytical indexes after to_sql(replace).
    with engine.begin() as conn:
        for stmt in POSTGRES_DDL_STATEMENTS[1:]:
            conn.execute(text(stmt))

    if agg_dir is not None:
        directory = Path(agg_dir)
        for agg_file in sorted(directory.glob("agg_*.parquet")):
            table_name = agg_file.stem
            agg_df = pd.read_parquet(agg_file)
            agg_df.to_sql(
                name=table_name,
                con=engine,
                if_exists="replace",
                index=False,
            )
            loaded_counts[table_name] = len(agg_df)

    logger.info("Loaded tables into PostgreSQL: %s", loaded_counts)
    return loaded_counts


def run_analytics_queries(engine: Engine) -> dict[str, pd.DataFrame]:
    """Execute every SQL query in ANALYTICS_QUERIES and return result DataFrames."""
    results: dict[str, pd.DataFrame] = {}
    with engine.connect() as conn:
        for name, query in ANALYTICS_QUERIES.items():
            results[name] = pd.read_sql_query(text(query), conn)
    return results


def load_analytics_bundle(
    processed_dir: Path | str,
    prefer_postgres: bool = True,
) -> dict[str, Any]:
    """Load real analytical SQL results from PostgreSQL or local Parquet + SQLite.

    Returns a dictionary containing:
    - `backend`: "postgresql" or "local_parquet_sql"
    - `tables`: dict of SQL query result DataFrames
    - `raw_sample`: small DataFrame preview + schema metadata from real data
    - `data_source`: explicit provenance label(s) present in the dataset
    - `notice`: clear note describing which backend served the results
    """
    if prefer_postgres:
        pg_engine = create_postgres_engine()
        if pg_engine is not None and check_connection(pg_engine):
            try:
                tables = run_analytics_queries(pg_engine)
                source_list = (
                    tables["overall"]["data_source"].dropna().astype(str).unique().tolist()
                    if not tables["overall"].empty
                    else []
                )
                return {
                    "backend": "postgresql",
                    "tables": tables,
                    "data_source": source_list,
                    "notice": "Connected to live PostgreSQL database.",
                }
            except SQLAlchemyError as exc:
                logger.warning("PostgreSQL query failed; falling back to local Parquet: %s", exc)
            finally:
                pg_engine.dispose()

    parquet_path = Path(processed_dir) / "processed_impressions.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Processed Parquet file not found at {parquet_path}. "
            "Run `python -m scripts.run_processing` first."
        )

    df = pd.read_parquet(parquet_path)
    # Normalize date/timestamp to ISO strings for consistent SQLite compatibility.
    sql_df = df.copy()
    if "timestamp" in sql_df.columns:
        sql_df["timestamp"] = pd.to_datetime(sql_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    if "event_date" in sql_df.columns:
        sql_df["event_date"] = pd.to_datetime(sql_df["event_date"]).dt.strftime("%Y-%m-%d")

    mem_engine = create_engine("sqlite:///:memory:")
    try:
        sql_df.to_sql("impressions", con=mem_engine, if_exists="replace", index=False)
        tables = run_analytics_queries(mem_engine)
    finally:
        mem_engine.dispose()

    source_list = (
        df["data_source"].dropna().astype(str).unique().tolist()
        if "data_source" in df.columns
        else ["unknown"]
    )
    return {
        "backend": "local_parquet_sql",
        "tables": tables,
        "data_source": source_list,
        "notice": (
            "PostgreSQL `.env` is not configured or unreachable; serving real "
            "processed Parquet data via identical SQL queries (in-memory SQLite)."
        ),
    }
