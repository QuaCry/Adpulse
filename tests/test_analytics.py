"""Unit tests for Phase 6: SQL analytics queries and database helpers."""

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine

from src.analytics.database import (
    get_postgres_url,
    load_analytics_bundle,
    run_analytics_queries,
)
from src.ingestion.synthetic_generator import generate_synthetic_impressions


def _build_processed_like_df(num_rows: int = 300) -> pd.DataFrame:
    df = generate_synthetic_impressions(num_rows=num_rows, seed=42, missing_rate=0.05)
    ts = pd.to_datetime(df["timestamp"])
    df["event_date"] = ts.dt.strftime("%Y-%m-%d")
    df["event_hour"] = ts.dt.hour
    df["day_of_week"] = ((ts.dt.dayofweek + 1) % 7) + 1
    df["is_weekend"] = df["day_of_week"].isin([1, 7]).astype(int)
    df["session_depth_is_missing"] = df["session_depth"].isna().astype(int)
    df["browser"] = df["browser"].fillna("unknown")
    df["country"] = df["country"].fillna("unknown")
    return df


def test_sql_analytics_queries_reconcile_totals() -> None:
    df = _build_processed_like_df(num_rows=500)
    engine = create_engine("sqlite:///:memory:")
    try:
        df.to_sql("impressions", con=engine, if_exists="replace", index=False)
        results = run_analytics_queries(engine)
    finally:
        engine.dispose()

    overall = results["overall"].iloc[0]
    assert int(overall["impressions"]) == 500
    assert int(overall["clicks"]) == int(df["click"].sum())
    assert float(overall["ctr"]) == pytest.approx(float(df["click"].mean()))
    assert overall["data_source"] == "synthetic"

    for table_name in ("by_campaign", "by_publisher", "by_device", "by_ad_format", "by_hour", "by_date"):
        part = results[table_name]
        assert int(part["impressions"].sum()) == 500
        assert int(part["clicks"].sum()) == int(df["click"].sum())
        assert part["ctr"].between(0.0, 1.0).all()

    quality = results["data_quality"].iloc[0]
    assert int(quality["missing_session_depth"]) == int(df["session_depth_is_missing"].sum())
    assert int(quality["unknown_browser"]) == int((df["browser"] == "unknown").sum())


def test_get_postgres_url_returns_none_without_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DB_PASSWORD", raising=False)
    monkeypatch.delenv("DB_NAME", raising=False)
    monkeypatch.delenv("DB_USER", raising=False)
    assert get_postgres_url() is None


def test_get_postgres_url_builds_sqlalchemy_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DB_HOST", "localhost")
    monkeypatch.setenv("DB_PORT", "5432")
    monkeypatch.setenv("DB_NAME", "adpulse")
    monkeypatch.setenv("DB_USER", "postgres")
    monkeypatch.setenv("DB_PASSWORD", "secret_p@ss")
    url = get_postgres_url()
    assert url is not None
    assert url.drivername == "postgresql+psycopg2"
    assert url.database == "adpulse"
    assert url.username == "postgres"


def test_load_analytics_bundle_falls_back_to_parquet_sql(tmp_path: Path) -> None:
    df = _build_processed_like_df(num_rows=120)
    df.to_parquet(tmp_path / "processed_impressions.parquet", index=False)

    bundle = load_analytics_bundle(processed_dir=tmp_path, prefer_postgres=False)
    assert bundle["backend"] == "local_parquet_sql"
    assert bundle["data_source"] == ["synthetic"]
    assert int(bundle["tables"]["overall"].iloc[0]["impressions"]) == 120
