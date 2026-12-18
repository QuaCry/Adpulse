"""Unit and integration tests for Phase 3: PySpark processing pipeline.

Uses a single module-scoped SparkSession so the JVM starts only once for the
whole test file (much faster than starting Spark per test).
"""

from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.schema import CRITEO_COLUMNS
from src.ingestion.synthetic_generator import generate_synthetic_impressions
from src.processing.pipeline import (
    clean_and_transform_spark,
    compute_aggregations_spark,
    read_impressions_spark,
    run_processing_pipeline,
    write_parquet_safe,
)
from src.processing.spark_session import create_spark_session


@pytest.fixture(scope="module")
def spark():
    session = create_spark_session(
        app_name="AdPulse-Test",
        master="local[2]",
        shuffle_partitions=2,
        driver_memory="1g",
        enable_ui=False,
    )
    yield session
    session.stop()


def test_clean_and_transform_synthetic(spark, tmp_path: Path) -> None:
    df = generate_synthetic_impressions(num_rows=12, seed=42, missing_rate=0.0)
    # Inject dirty values to verify every PySpark cleaning rule.
    df.loc[0, "click"] = 3  # invalid label -> dropped
    df.loc[1, "impression_id"] = df.loc[2, "impression_id"]  # duplicate -> dropped
    df.loc[3, "timestamp"] = "bad-timestamp"  # invalid ts -> dropped
    df.loc[4, "session_depth"] = -2.0  # negative -> NULL + missing flag = 1
    df.loc[5, "device_type"] = "  Mobile  "  # whitespace + mixed case -> "mobile"
    df.loc[5, "country"] = " us "  # whitespace + lower -> "US"
    df.loc[6, "browser"] = None  # missing categorical -> "unknown"

    csv_path = tmp_path / "dirty_synthetic.csv"
    df.to_csv(csv_path, index=False)

    raw_sdf = read_impressions_spark(spark, csv_path, schema_name="synthetic")
    cleaned_sdf = clean_and_transform_spark(raw_sdf, schema_name="synthetic")
    pdf = cleaned_sdf.toPandas()

    # 12 - 1 (bad click) - 1 (dup id) - 1 (bad ts) = 9 valid rows.
    assert len(pdf) == 9
    assert set(pdf["click"].unique()).issubset({0, 1})
    assert pdf["data_source"].unique().tolist() == ["synthetic"]

    # Derived calendar columns exist and are valid.
    for col in ("event_date", "event_hour", "day_of_week", "is_weekend", "session_depth_is_missing"):
        assert col in pdf.columns
    assert pdf["event_hour"].between(0, 23).all()
    assert set(pdf["is_weekend"].unique()).issubset({0, 1})

    # Verify categorical normalization and missing-value rules.
    row_5 = pdf.loc[pdf["impression_id"] == df.loc[5, "impression_id"]].iloc[0]
    assert row_5["device_type"] == "mobile"
    assert row_5["country"] == "US"

    row_6 = pdf.loc[pdf["impression_id"] == df.loc[6, "impression_id"]].iloc[0]
    assert row_6["browser"] == "unknown"

    row_4 = pdf.loc[pdf["impression_id"] == df.loc[4, "impression_id"]].iloc[0]
    assert pd.isna(row_4["session_depth"])
    assert row_4["session_depth_is_missing"] == 1


def test_clean_and_aggregate_criteo_tsv(spark, tmp_path: Path) -> None:
    tsv_path = tmp_path / "train.txt"
    row_1 = ["0"] + ["5"] * 13 + ["AbCd1234"] * 26
    row_2 = ["1"] + [""] * 13 + [""] * 26
    row_3 = ["invalid"] + ["1"] * 13 + ["deadbeef"] * 26
    tsv_path.write_text(
        "\n".join(["\t".join(row_1), "\t".join(row_2), "\t".join(row_3)]),
        encoding="utf-8",
    )

    raw_sdf = read_impressions_spark(spark, tsv_path, schema_name="criteo")
    cleaned_sdf = clean_and_transform_spark(raw_sdf, schema_name="criteo")
    pdf = cleaned_sdf.toPandas()

    assert list(pdf.columns[:40]) == list(CRITEO_COLUMNS)
    assert len(pdf) == 2
    assert pdf["data_source"].unique().tolist() == ["criteo"]
    assert pdf.loc[pdf["click"] == 0, "C1"].iloc[0] == "abcd1234"
    assert pdf.loc[pdf["click"] == 1, "C1"].iloc[0] == "unknown"
    assert pd.isna(pdf.loc[pdf["click"] == 1, "I1"].iloc[0])

    aggs = compute_aggregations_spark(cleaned_sdf, schema_name="criteo")
    assert set(aggs.keys()) == {"overall", "by_c1"}
    overall = aggs["overall"].collect()[0]
    assert overall["impressions"] == 2
    assert overall["clicks"] == 1
    assert overall["ctr"] == pytest.approx(0.5)


def test_aggregations_synthetic_totals_match(spark, tmp_path: Path) -> None:
    df = generate_synthetic_impressions(num_rows=300, seed=7, missing_rate=0.05)
    csv_path = tmp_path / "syn.csv"
    df.to_csv(csv_path, index=False)

    raw_sdf = read_impressions_spark(spark, csv_path, schema_name="synthetic")
    cleaned_sdf = clean_and_transform_spark(raw_sdf, schema_name="synthetic")
    aggs = compute_aggregations_spark(cleaned_sdf, schema_name="synthetic")

    overall = aggs["overall"].toPandas().iloc[0]
    assert overall["impressions"] == 300
    assert overall["clicks"] == int(df["click"].sum())
    assert overall["ctr"] == pytest.approx(df["click"].mean())

    for key in ("by_campaign", "by_publisher", "by_device", "by_ad_format", "by_hour", "by_date"):
        part_df = aggs[key].toPandas()
        assert int(part_df["impressions"].sum()) == int(overall["impressions"])
        assert int(part_df["clicks"].sum()) == int(overall["clicks"])
        assert part_df["ctr"].between(0.0, 1.0).all()


def test_max_rows_and_write_parquet_safe(spark, tmp_path: Path) -> None:
    df = generate_synthetic_impressions(num_rows=100, seed=11, missing_rate=0.02)
    csv_path = tmp_path / "syn100.csv"
    df.to_csv(csv_path, index=False)

    raw_sdf = read_impressions_spark(spark, csv_path, schema_name="synthetic", max_rows=30)
    assert raw_sdf.count() == 30

    out_path = tmp_path / "out.parquet"
    mode = write_parquet_safe(raw_sdf, out_path)
    assert mode in {"spark_native", "pyarrow_windows_fallback"}
    loaded = pd.read_parquet(out_path)
    assert len(loaded) == 30


def test_run_processing_pipeline_end_to_end(tmp_path: Path) -> None:
    df = generate_synthetic_impressions(num_rows=200, seed=99, missing_rate=0.03)
    csv_path = tmp_path / "syn_e2e.csv"
    df.to_csv(csv_path, index=False)
    out_dir = tmp_path / "processed"

    summary = run_processing_pipeline(
        input_path=csv_path,
        output_dir=out_dir,
        schema_name="synthetic",
        master="local[2]",
    )

    assert summary["raw_rows"] == 200
    assert summary["processed_rows"] == 200
    assert summary["dropped_rows"] == 0
    assert Path(summary["processed_path"]).exists()
    assert summary["overall"]["data_source"] == "synthetic"
    for agg_path in summary["saved_aggregations"].values():
        assert Path(agg_path).exists()
