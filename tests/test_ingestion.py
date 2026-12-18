"""Unit tests for Phase 2: config loading, schema validation, ingestion, and synthetic data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.ingestion.loader import clean_ingested_data, load_csv
from src.ingestion.schema import (
    CRITEO_COLUMNS,
    SchemaValidationError,
    validate_dataframe,
)
from src.ingestion.synthetic_generator import (
    generate_synthetic_impressions,
    save_synthetic_dataset,
)


def test_load_config_reads_yaml() -> None:
    config = load_config()
    assert config["project"]["name"] == "AdPulse"
    assert isinstance(config["project"]["random_seed"], int)
    resolved = resolve_path(config["data"]["synthetic_path"])
    assert resolved.is_absolute()
    assert resolved.name == "impressions_synthetic.csv"


def test_synthetic_generator_is_reproducible() -> None:
    df_a = generate_synthetic_impressions(num_rows=500, seed=123, missing_rate=0.02)
    df_b = generate_synthetic_impressions(num_rows=500, seed=123, missing_rate=0.02)
    df_c = generate_synthetic_impressions(num_rows=500, seed=999, missing_rate=0.02)

    pd.testing.assert_frame_equal(df_a, df_b)
    assert not df_a["click"].equals(df_c["click"]) or not df_a["campaign_id"].equals(
        df_c["campaign_id"]
    )


def test_synthetic_generator_labels_and_constraints() -> None:
    df = generate_synthetic_impressions(num_rows=2000, seed=42, missing_rate=0.05)

    assert len(df) == 2000
    assert df["data_source"].unique().tolist() == ["synthetic"]
    assert set(df["click"].unique()).issubset({0, 1})
    # With 2000 rows and realistic CTR signal, clicks should be relatively rare (< 30%) and > 0.
    ctr = df["click"].mean()
    assert 0.0 < ctr < 0.30
    # Missing values should appear in nullable columns when missing_rate=0.05.
    assert df[["browser", "country", "session_depth"]].isna().sum().sum() > 0


def test_synthetic_generator_rejects_invalid_args() -> None:
    with pytest.raises(ValueError, match="num_rows"):
        generate_synthetic_impressions(num_rows=0)
    with pytest.raises(ValueError, match="missing_rate"):
        generate_synthetic_impressions(num_rows=10, missing_rate=0.9)


def test_validate_synthetic_dataframe_valid() -> None:
    df = generate_synthetic_impressions(num_rows=200, seed=42, missing_rate=0.0)
    report = validate_dataframe(df, schema_name="synthetic", raise_on_error=True)

    assert report.is_valid is True
    assert report.row_count == 200
    assert report.missing_columns == []
    assert report.errors == []


def test_validate_synthetic_catches_missing_column_and_wrong_source() -> None:
    df = generate_synthetic_impressions(num_rows=50, seed=42, missing_rate=0.0)
    df = df.drop(columns=["campaign_id"])
    df["data_source"] = "real"

    report = validate_dataframe(df, schema_name="synthetic")
    assert report.is_valid is False
    assert "campaign_id" in report.missing_columns
    assert any("data_source" in err for err in report.errors)

    with pytest.raises(SchemaValidationError):
        validate_dataframe(df, schema_name="synthetic", raise_on_error=True)


def test_validate_synthetic_catches_null_data_source() -> None:
    df = generate_synthetic_impressions(num_rows=20, seed=42, missing_rate=0.0)
    df.loc[0, "data_source"] = np.nan

    report = validate_dataframe(df, schema_name="synthetic")
    assert report.is_valid is False
    assert any("nulls=1" in err for err in report.errors)


def test_validate_criteo_dataframe() -> None:
    row = [0] + [1, 2, np.nan, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13] + [
        f"a{i:07x}" for i in range(26)
    ]
    df = pd.DataFrame([row], columns=list(CRITEO_COLUMNS))
    report = validate_dataframe(df, schema_name="criteo", raise_on_error=True)

    assert report.is_valid is True
    assert report.null_counts["I3"] == 1


def test_load_csv_synthetic_and_max_rows(tmp_path: Path) -> None:
    df = generate_synthetic_impressions(num_rows=100, seed=42, missing_rate=0.02)
    csv_path = save_synthetic_dataset(df, tmp_path / "syn.csv")

    loaded_df, report = load_csv(csv_path, schema_name="synthetic", max_rows=25)
    assert report.is_valid is True
    assert len(loaded_df) == 25


def test_load_csv_criteo_headerless_tsv(tmp_path: Path) -> None:
    tsv_path = tmp_path / "train.txt"
    row_1 = ["0"] + ["1"] * 13 + ["deadbeef"] * 26
    row_2 = ["1"] + [""] * 13 + ["cafebabe"] * 26
    tsv_path.write_text("\n".join(["\t".join(row_1), "\t".join(row_2)]), encoding="utf-8")

    loaded_df, report = load_csv(tsv_path, schema_name="criteo")
    assert report.is_valid is True
    assert list(loaded_df.columns) == list(CRITEO_COLUMNS)
    assert len(loaded_df) == 2
    assert loaded_df.loc[1, "click"] == 1
    assert pd.isna(loaded_df.loc[1, "I1"])


def test_load_csv_missing_file_and_empty_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "does_not_exist.csv", schema_name="synthetic")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    loaded_df, report = load_csv(empty_csv, schema_name="synthetic")
    assert loaded_df.empty
    assert report.is_valid is False


def test_clean_ingested_data_synthetic_fixes_bad_rows() -> None:
    df = generate_synthetic_impressions(num_rows=10, seed=42, missing_rate=0.0)
    # Introduce bad click, duplicate impression_id, bad timestamp, and negative session_depth.
    df.loc[0, "click"] = 2
    df.loc[1, "impression_id"] = df.loc[2, "impression_id"]
    df.loc[3, "timestamp"] = "not-a-timestamp"
    df.loc[4, "session_depth"] = -5
    df.loc[5, "session_depth"] = np.nan

    report = validate_dataframe(df, schema_name="synthetic")
    assert report.invalid_value_counts["click"] == 1
    assert report.invalid_value_counts["session_depth"] == 1
    assert report.invalid_value_counts["timestamp"] == 1
    assert report.invalid_value_counts["duplicate_impression_id"] == 1

    cleaned = clean_ingested_data(df, schema_name="synthetic")
    # Dropped rows: idx 0 (bad click), idx 2 (dup id), idx 3 (bad timestamp) -> 7 left.
    assert len(cleaned) == 7
    assert pd.api.types.is_datetime64_any_dtype(cleaned["timestamp"])
    assert pd.api.types.is_integer_dtype(cleaned["click"])
    # Negative value became NaN; original NaN remained NaN (no global imputation yet).
    assert cleaned["session_depth"].isna().sum() == 2


def test_clean_ingested_data_criteo_tags_data_source() -> None:
    row = [1] + [str(i) for i in range(13)] + ["abcd1234"] * 26
    df = pd.DataFrame([row], columns=list(CRITEO_COLUMNS))
    cleaned = clean_ingested_data(df, schema_name="criteo")

    assert cleaned["data_source"].unique().tolist() == ["criteo"]
    assert pd.api.types.is_integer_dtype(cleaned["click"])
    assert pd.api.types.is_numeric_dtype(cleaned["I1"])
