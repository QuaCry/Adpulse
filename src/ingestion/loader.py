"""CSV/TSV ingestion and safe cleaning utilities for AdPulse.

Supports:
- Synthetic CSV files matching SYNTHETIC_SCHEMA.
- Criteo Display Advertising Challenge files (headerless tab-separated
  `train.txt` or headered CSV matching CRITEO_SCHEMA).

Design principle: Cleaning in Module 1 only fixes clear data-integrity issues
(corrupt labels, duplicate IDs, unparseable timestamps, impossible negative
session depths). It intentionally does NOT fill missing feature values using
dataset-wide statistics (like mean/median) so we avoid data leakage before
splitting into train and test sets.
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd

from src.ingestion.schema import (
    CRITEO_COLUMNS,
    ValidationReport,
    get_schema,
    validate_dataframe,
)

logger = logging.getLogger(__name__)


def load_csv(
    file_path: Path | str,
    schema_name: str = "synthetic",
    max_rows: int | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
    raise_on_validation_error: bool = False,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Load an advertising impression CSV/TSV file and validate its schema.

    Args:
        file_path: Path to the input CSV or TSV file.
        schema_name: "synthetic" or "criteo".
        max_rows: Optional limit on rows read (useful for large Criteo files).
        delimiter: Field separator. Defaults to "," for synthetic and "\\t" for
            Criteo `.txt` files ("," for Criteo `.csv` files).
        has_header: Whether the file contains a header row. Defaults to True for
            synthetic and False for Criteo `.txt` files (True for `.csv`).
        raise_on_validation_error: Raise SchemaValidationError if invalid.

    Returns:
        Tuple of (DataFrame, ValidationReport).

    Raises:
        FileNotFoundError: If `file_path` does not exist.
        ValueError: If `max_rows` is non-positive or schema name is unsupported.
        SchemaValidationError: If validation fails and `raise_on_validation_error=True`.
    """
    schema = get_schema(schema_name)
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    if max_rows is not None and max_rows <= 0:
        raise ValueError(f"max_rows must be positive when provided, got {max_rows}")

    is_txt = path.suffix.lower() in {".txt", ".tsv"}
    if delimiter is None:
        delimiter = "\t" if (schema.name == "criteo" and is_txt) else ","
    if has_header is None:
        has_header = False if (schema.name == "criteo" and is_txt) else True

    read_kwargs: dict = {
        "filepath_or_buffer": path,
        "sep": delimiter,
        "nrows": max_rows,
        "low_memory": False,
    }
    if has_header:
        read_kwargs["header"] = 0
    else:
        read_kwargs["header"] = None
        if schema.name == "criteo":
            read_kwargs["names"] = list(CRITEO_COLUMNS)

    logger.info(
        "Loading %s dataset from %s (delimiter=%r, header=%s, max_rows=%s)",
        schema.name,
        path,
        delimiter,
        has_header,
        max_rows,
    )

    try:
        df = pd.read_csv(**read_kwargs)
    except pd.errors.EmptyDataError:
        logger.warning("Input file is completely empty: %s", path)
        df = pd.DataFrame()

    report = validate_dataframe(
        df=df,
        schema_name=schema.name,
        raise_on_error=raise_on_validation_error,
    )
    return df, report


def clean_ingested_data(df: pd.DataFrame, schema_name: str) -> pd.DataFrame:
    """Apply safe, leakage-free cleaning rules after schema validation.

    Actions performed:
    - Copy input so the caller's DataFrame is never mutated unexpectedly.
    - Coerce `click` to numeric and drop rows without valid binary labels (0/1).
    - Drop duplicate `impression_id` rows if present (keeping the first record).
    - Coerce numeric columns (`errors="coerce"` turns corrupt text into NaN).
    - Replace impossible negative values (e.g. negative `session_depth`) with NaN.
    - Parse `timestamp` into datetime; drop rows with unparseable timestamps.
    - Tag Criteo rows with `data_source = "criteo"` if missing.

    Returns:
        Cleaned copy of the DataFrame.
    """
    schema = get_schema(schema_name)
    cleaned = df.copy()
    initial_rows = len(cleaned)

    if cleaned.empty:
        return cleaned

    # 1. Keep only rows with valid binary click labels (0 or 1).
    if schema.target_column in cleaned.columns:
        click_numeric = pd.to_numeric(cleaned[schema.target_column], errors="coerce")
        valid_click_mask = click_numeric.isin([0, 1])
        dropped_clicks = int((~valid_click_mask).sum())
        if dropped_clicks > 0:
            logger.info("Dropping %d row(s) with invalid/missing click label.", dropped_clicks)
            cleaned = cleaned.loc[valid_click_mask].copy()
            click_numeric = click_numeric.loc[valid_click_mask]
        cleaned[schema.target_column] = click_numeric.astype(int)

    # 2. Remove duplicate impression IDs when available.
    if schema.id_column and schema.id_column in cleaned.columns:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=[schema.id_column], keep="first").copy()
        dropped_dups = before - len(cleaned)
        if dropped_dups > 0:
            logger.info("Dropping %d duplicate '%s' row(s).", dropped_dups, schema.id_column)

    # 3. Parse timestamps and drop invalid/missing timestamps.
    for col in schema.timestamp_columns:
        if col in cleaned.columns:
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")
            invalid_ts = cleaned[col].isna()
            dropped_ts = int(invalid_ts.sum())
            if dropped_ts > 0:
                logger.info("Dropping %d row(s) with invalid/missing '%s'.", dropped_ts, col)
                cleaned = cleaned.loc[~invalid_ts].copy()

    # 4. Coerce numeric columns and convert invalid negatives to NaN (no global imputation).
    for col in schema.numeric_columns:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            if col in schema.non_negative_columns:
                neg_mask = cleaned[col] < 0
                neg_count = int(neg_mask.sum())
                if neg_count > 0:
                    logger.info(
                        "Setting %d negative value(s) in '%s' to NaN.", neg_count, col
                    )
                    cleaned.loc[neg_mask, col] = np.nan

    # 5. Explicitly tag real Criteo records so data provenance stays clear downstream.
    if schema.name == "criteo" and "data_source" not in cleaned.columns:
        cleaned["data_source"] = "criteo"

    cleaned = cleaned.reset_index(drop=True)
    logger.info(
        "Cleaning complete [%s]: kept %s / %s rows (dropped %s).",
        schema.name,
        f"{len(cleaned):,}",
        f"{initial_rows:,}",
        f"{initial_rows - len(cleaned):,}",
    )
    return cleaned
