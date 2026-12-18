"""Input schema definitions and validation logic for advertising impression data.

AdPulse supports two explicit schemas:
1. "synthetic": Development and testing schema with human-readable ad-tech
   columns (campaign, publisher, device, timestamp) and a mandatory
   `data_source` column set to "synthetic".
2. "criteo": Real-world Criteo Display Advertising Challenge schema
   (`click`, `I1`-`I13`, `C1`-`C26`).
"""

from dataclasses import dataclass, field
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Criteo Display Advertising Challenge raw train.txt columns (40 total).
CRITEO_INT_COLUMNS: tuple[str, ...] = tuple(f"I{i}" for i in range(1, 14))
CRITEO_CAT_COLUMNS: tuple[str, ...] = tuple(f"C{i}" for i in range(1, 27))
CRITEO_COLUMNS: tuple[str, ...] = ("click",) + CRITEO_INT_COLUMNS + CRITEO_CAT_COLUMNS

# Synthetic schema columns used for development, testing, and full analytics demos.
# Note: No revenue or eCPM columns are included because we do not fabricate revenue.
SYNTHETIC_COLUMNS: tuple[str, ...] = (
    "impression_id",
    "timestamp",
    "campaign_id",
    "publisher_id",
    "device_type",
    "os",
    "browser",
    "country",
    "ad_format",
    "ad_slot_position",
    "session_depth",
    "click",
    "data_source",
)


@dataclass(frozen=True)
class DatasetSchema:
    """Declarative specification of expected columns and constraints."""

    name: str
    required_columns: tuple[str, ...]
    target_column: str
    numeric_columns: tuple[str, ...]
    non_negative_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    timestamp_columns: tuple[str, ...] = ()
    id_column: str | None = None
    expected_data_source: str | None = None


SYNTHETIC_SCHEMA = DatasetSchema(
    name="synthetic",
    required_columns=SYNTHETIC_COLUMNS,
    target_column="click",
    numeric_columns=("session_depth",),
    non_negative_columns=("session_depth",),
    categorical_columns=(
        "campaign_id",
        "publisher_id",
        "device_type",
        "os",
        "browser",
        "country",
        "ad_format",
        "ad_slot_position",
    ),
    timestamp_columns=("timestamp",),
    id_column="impression_id",
    expected_data_source="synthetic",
)

CRITEO_SCHEMA = DatasetSchema(
    name="criteo",
    required_columns=CRITEO_COLUMNS,
    target_column="click",
    numeric_columns=CRITEO_INT_COLUMNS,
    non_negative_columns=(),  # Some Criteo integers (e.g. I2) can legitimately be negative.
    categorical_columns=CRITEO_CAT_COLUMNS,
    timestamp_columns=(),
    id_column=None,
    expected_data_source=None,
)

SCHEMAS: dict[str, DatasetSchema] = {
    SYNTHETIC_SCHEMA.name: SYNTHETIC_SCHEMA,
    CRITEO_SCHEMA.name: CRITEO_SCHEMA,
}


class SchemaValidationError(ValueError):
    """Raised when input data fails critical schema validation checks."""


@dataclass
class ValidationReport:
    """Summary produced after validating an impression DataFrame."""

    schema_name: str
    is_valid: bool
    row_count: int
    column_count: int
    missing_columns: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)
    null_counts: dict[str, int] = field(default_factory=dict)
    invalid_value_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def format_summary(self) -> str:
        """Return a readable multi-line summary for logs and CLI output."""
        status = "VALID" if self.is_valid else "INVALID"
        lines = [
            f"Schema validation [{self.schema_name}]: {status}",
            f"  Rows: {self.row_count:,} | Columns: {self.column_count}",
        ]
        if self.missing_columns:
            lines.append(f"  Missing columns: {', '.join(self.missing_columns)}")
        if self.extra_columns:
            lines.append(f"  Extra columns: {', '.join(self.extra_columns)}")
        non_zero_nulls = {k: v for k, v in self.null_counts.items() if v > 0}
        if non_zero_nulls:
            lines.append(f"  Null counts (non-zero): {non_zero_nulls}")
        if self.invalid_value_counts:
            lines.append(f"  Invalid values: {self.invalid_value_counts}")
        for warning in self.warnings:
            lines.append(f"  Warning: {warning}")
        for error in self.errors:
            lines.append(f"  Error: {error}")
        return "\n".join(lines)


def get_schema(schema_name: str) -> DatasetSchema:
    """Look up a registered schema by name."""
    key = schema_name.strip().lower()
    if key not in SCHEMAS:
        supported = ", ".join(sorted(SCHEMAS.keys()))
        raise ValueError(f"Unsupported schema '{schema_name}'. Supported: {supported}")
    return SCHEMAS[key]


def validate_dataframe(
    df: pd.DataFrame,
    schema_name: str,
    raise_on_error: bool = False,
) -> ValidationReport:
    """Validate columns, null counts, and value constraints for an impression table.

    Note: Missing values in feature columns and isolated bad rows (e.g. a
    corrupt numeric string or invalid click value) are recorded in the report
    and handled during cleaning. Structural errors (empty dataset, missing
    required columns, or mislabeled synthetic data) mark `is_valid=False`.

    Args:
        df: Input Pandas DataFrame.
        schema_name: Either "synthetic" or "criteo".
        raise_on_error: If True, raise SchemaValidationError when `is_valid` is False.

    Returns:
        ValidationReport detailing checks, counts, warnings, and errors.
    """
    schema = get_schema(schema_name)
    actual_columns = set(df.columns)
    required_set = set(schema.required_columns)

    missing_columns = [col for col in schema.required_columns if col not in actual_columns]
    extra_columns = sorted(actual_columns - required_set)

    report = ValidationReport(
        schema_name=schema.name,
        is_valid=True,
        row_count=len(df),
        column_count=len(df.columns),
        missing_columns=missing_columns,
        extra_columns=extra_columns,
    )

    if df.empty:
        report.errors.append("Dataset has 0 rows.")
        report.is_valid = False

    if missing_columns:
        report.errors.append(f"Missing required columns: {missing_columns}")
        report.is_valid = False

    if extra_columns:
        report.warnings.append(f"Unexpected extra columns found: {extra_columns}")

    # Count missing values for all present required columns.
    for col in schema.required_columns:
        if col in df.columns:
            report.null_counts[col] = int(df[col].isna().sum())

    # Validate binary target column (`click` must be 0 or 1).
    if schema.target_column in df.columns and not df.empty:
        click_numeric = pd.to_numeric(df[schema.target_column], errors="coerce")
        invalid_click_mask = click_numeric.isna() | ~click_numeric.isin([0, 1])
        invalid_click_count = int(invalid_click_mask.sum())
        if invalid_click_count > 0:
            report.invalid_value_counts[schema.target_column] = invalid_click_count
            report.warnings.append(
                f"{invalid_click_count} row(s) have invalid or missing "
                f"'{schema.target_column}' labels (expected 0 or 1)."
            )

    # Validate numeric columns (check non-numeric strings and negative constraints).
    for col in schema.numeric_columns:
        if col not in df.columns or df.empty:
            continue
        raw_series = df[col]
        numeric_series = pd.to_numeric(raw_series, errors="coerce")
        non_numeric_count = int((raw_series.notna() & numeric_series.isna()).sum())
        negative_count = 0
        if col in schema.non_negative_columns:
            negative_count = int((numeric_series < 0).sum())

        total_invalid = non_numeric_count + negative_count
        if total_invalid > 0:
            report.invalid_value_counts[col] = total_invalid
            report.warnings.append(
                f"Column '{col}' has {non_numeric_count} non-numeric and "
                f"{negative_count} negative value(s)."
            )

    # Validate timestamp columns.
    for col in schema.timestamp_columns:
        if col not in df.columns or df.empty:
            continue
        raw_ts = df[col]
        parsed_ts = pd.to_datetime(raw_ts, errors="coerce")
        invalid_ts_count = int((raw_ts.notna() & parsed_ts.isna()).sum())
        if invalid_ts_count > 0:
            report.invalid_value_counts[col] = invalid_ts_count
            report.warnings.append(
                f"Column '{col}' has {invalid_ts_count} unparseable timestamp(s)."
            )

    # Check duplicate IDs when an impression ID column exists.
    if schema.id_column and schema.id_column in df.columns and not df.empty:
        dup_count = int(df[schema.id_column].duplicated().sum())
        if dup_count > 0:
            report.invalid_value_counts[f"duplicate_{schema.id_column}"] = dup_count
            report.warnings.append(
                f"Found {dup_count} duplicate value(s) in '{schema.id_column}'."
            )

    # Enforce explicit labeling for synthetic datasets (no missing or foreign labels).
    if schema.expected_data_source and "data_source" in df.columns and not df.empty:
        null_source_count = int(df["data_source"].isna().sum())
        values = set(df["data_source"].dropna().astype(str).unique())
        if null_source_count > 0 or values != {schema.expected_data_source}:
            report.errors.append(
                f"Expected 'data_source' to contain only "
                f"'{schema.expected_data_source}' with no nulls; "
                f"found values={sorted(values)}, nulls={null_source_count}."
            )
            report.is_valid = False

    if raise_on_error and not report.is_valid:
        raise SchemaValidationError(report.format_summary())

    logger.info(report.format_summary())
    return report
