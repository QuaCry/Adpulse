"""Module 2: PySpark data reading, cleaning, transformation, and aggregation.

Design highlights:
- Uses explicit StructType schemas (faster and safer than `inferSchema=True`,
  which requires an extra full scan over the file).
- Reuses column lists from `src.ingestion.schema` as the single source of truth.
- Avoids global statistical imputation (mean/median) before train/test splitting
  to prevent data leakage. Missing categoricals become the constant "unknown",
  and missing numeric `session_depth` stays NULL with an explicit indicator flag.
- On Windows without Hadoop `winutils.exe`, transparently writes manageable
  local Parquet outputs using PyArrow while keeping ALL cleaning, transforms,
  and aggregations inside PySpark.
"""

import logging
import os
from pathlib import Path
import time
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from src.ingestion.schema import (
    CRITEO_COLUMNS,
    SYNTHETIC_COLUMNS,
    get_schema,
)
from src.processing.spark_session import create_spark_session, has_hadoop_winutils

logger = logging.getLogger(__name__)


def build_raw_spark_schema(schema_name: str) -> StructType:
    """Build an all-string raw read schema so corrupt values never silently drop.

    Reading raw text columns as StringType first lets us validate and cast
    explicitly with full visibility into invalid rows (just like `errors="coerce"`
    in Pandas ingestion).
    """
    schema = get_schema(schema_name)
    columns = SYNTHETIC_COLUMNS if schema.name == "synthetic" else CRITEO_COLUMNS
    return StructType([StructField(col_name, StringType(), nullable=True) for col_name in columns])


def read_impressions_spark(
    spark: SparkSession,
    file_path: Path | str,
    schema_name: str = "synthetic",
    max_rows: int | None = None,
    delimiter: str | None = None,
    has_header: bool | None = None,
) -> DataFrame:
    """Read impression CSV/TSV records into a PySpark DataFrame."""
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

    spark_schema = build_raw_spark_schema(schema.name)
    df = (
        spark.read.option("header", "true" if has_header else "false")
        .option("sep", delimiter)
        .option("mode", "PERMISSIVE")
        .schema(spark_schema)
        .csv(str(path))
    )
    if max_rows is not None:
        df = df.limit(max_rows)

    logger.info(
        "Loaded Spark DataFrame [%s] from %s (delimiter=%r, header=%s, max_rows=%s)",
        schema.name,
        path,
        delimiter,
        has_header,
        max_rows,
    )
    return df


def _clean_categorical_column(col_expr, uppercase: bool = False):
    """Trim whitespace, normalize case, and map nulls/blanks to 'unknown'."""
    trimmed = F.trim(col_expr)
    normalized = F.upper(trimmed) if uppercase else F.lower(trimmed)
    return F.when(trimmed.isNull() | (trimmed == ""), F.lit("unknown")).otherwise(normalized)


def clean_and_transform_spark(df: DataFrame, schema_name: str = "synthetic") -> DataFrame:
    """Clean records and derive safe row-level columns inside PySpark.

    Note: Every transformation here depends ONLY on the single row itself
    (no cross-row statistics), so it introduces zero data leakage.
    """
    schema = get_schema(schema_name)

    # 1. Validate binary click label (`0` or `1`) and cast to integer.
    click_num = F.col(schema.target_column).cast(DoubleType())
    cleaned = df.filter(click_num.isin(0.0, 1.0)).withColumn(
        schema.target_column, click_num.cast("int")
    )

    if schema.name == "synthetic":
        # 2. Enforce explicit synthetic provenance tag.
        cleaned = cleaned.withColumn(
            "data_source",
            F.when(
                F.col("data_source").isNull() | (F.trim(F.col("data_source")) == ""),
                F.lit("invalid"),
            ).otherwise(F.lower(F.trim(F.col("data_source")))),
        ).filter(F.col("data_source") == "synthetic")

        # 3. Drop duplicate impression IDs.
        cleaned = cleaned.filter(
            F.col("impression_id").isNotNull() & (F.trim(F.col("impression_id")) != "")
        ).dropDuplicates(["impression_id"])

        # 4. Parse timestamp and drop invalid timestamps; add calendar columns.
        ts_col = F.to_timestamp(F.col("timestamp"))
        cleaned = (
            cleaned.withColumn("timestamp", ts_col)
            .filter(F.col("timestamp").isNotNull())
            .withColumn("event_date", F.to_date(F.col("timestamp")))
            .withColumn("event_hour", F.hour(F.col("timestamp")))
            # Spark dayofweek: 1=Sunday, 7=Saturday.
            .withColumn("day_of_week", F.dayofweek(F.col("timestamp")))
            .withColumn(
                "is_weekend",
                F.when(F.col("day_of_week").isin(1, 7), F.lit(1)).otherwise(F.lit(0)),
            )
        )

        # 5. Clean numeric `session_depth` without global mean/median imputation.
        depth_raw = F.col("session_depth").cast(DoubleType())
        cleaned = cleaned.withColumn(
            "session_depth",
            F.when(depth_raw < 0, F.lit(None).cast(DoubleType())).otherwise(depth_raw),
        ).withColumn(
            "session_depth_is_missing",
            F.when(F.col("session_depth").isNull(), F.lit(1)).otherwise(F.lit(0)),
        )

        # 6. Standardize categorical strings and fill missing with constant "unknown".
        for col_name in schema.categorical_columns:
            if col_name == "country":
                cleaned = cleaned.withColumn(
                    col_name, _clean_categorical_column(F.col(col_name), uppercase=True)
                )
            else:
                cleaned = cleaned.withColumn(
                    col_name, _clean_categorical_column(F.col(col_name), uppercase=False)
                )
    else:
        # Criteo real-world schema: I1-I13 numeric, C1-C26 hashed categoricals.
        for col_name in schema.numeric_columns:
            cleaned = cleaned.withColumn(col_name, F.col(col_name).cast(DoubleType()))
        for col_name in schema.categorical_columns:
            cleaned = cleaned.withColumn(
                col_name, _clean_categorical_column(F.col(col_name), uppercase=False)
            )
        cleaned = cleaned.withColumn("data_source", F.lit("criteo"))

    return cleaned


def _ctr_expr():
    """Safe CTR expression returning 0.0 if impressions == 0."""
    return F.when(
        F.count(F.lit(1)) > 0,
        F.sum(F.col("click")) / F.count(F.lit(1)),
    ).otherwise(F.lit(0.0))


def compute_aggregations_spark(
    df: DataFrame, schema_name: str = "synthetic"
) -> dict[str, DataFrame]:
    """Compute advertising performance aggregations using PySpark groupBy."""
    schema = get_schema(schema_name)

    overall = df.agg(
        F.count(F.lit(1)).cast("long").alias("impressions"),
        F.coalesce(F.sum(F.col("click")), F.lit(0)).cast("long").alias("clicks"),
        _ctr_expr().alias("ctr"),
    ).withColumn("data_source", F.lit(schema.name))

    aggregations: dict[str, DataFrame] = {"overall": overall}

    if schema.name == "synthetic":
        group_specs = {
            "by_campaign": ("campaign_id", "impressions", True),
            "by_publisher": ("publisher_id", "impressions", True),
            "by_device": ("device_type", "impressions", True),
            "by_ad_format": ("ad_format", "impressions", True),
            "by_hour": ("event_hour", "event_hour", False),
            "by_date": ("event_date", "event_date", False),
        }
        for agg_name, (group_col, order_col, descending) in group_specs.items():
            agg_df = df.groupBy(group_col).agg(
                F.count(F.lit(1)).cast("long").alias("impressions"),
                F.sum(F.col("click")).cast("long").alias("clicks"),
                _ctr_expr().alias("ctr"),
            )
            agg_df = agg_df.orderBy(F.col(order_col).desc() if descending else F.col(order_col).asc())
            aggregations[agg_name] = agg_df
    else:
        # Criteo has no named campaign/publisher/device fields; aggregate an anonymized feature.
        aggregations["by_c1"] = (
            df.groupBy("C1")
            .agg(
                F.count(F.lit(1)).cast("long").alias("impressions"),
                F.sum(F.col("click")).cast("long").alias("clicks"),
                _ctr_expr().alias("ctr"),
            )
            .orderBy(F.col("impressions").desc())
            .limit(20)
        )

    return aggregations


def write_parquet_safe(spark_df: DataFrame, output_path: Path | str) -> str:
    """Write a PySpark DataFrame to Parquet, handling Windows without winutils.exe.

    Returns:
        Write mode used: "spark_native" or "pyarrow_windows_fallback".
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if has_hadoop_winutils():
        spark_df.write.mode("overwrite").parquet(str(path))
        return "spark_native"

    # Windows local fallback: Spark already executed all transforms/aggregations
    # in the JVM; only final local Parquet serialization uses PyArrow.
    logger.warning(
        "HADOOP_HOME/winutils.exe not detected on Windows (%s). Writing local "
        "Parquet via PyArrow fallback (suitable only for manageable local subsets).",
        os.name,
    )
    pdf = spark_df.toPandas()
    pdf.to_parquet(path, index=False)
    return "pyarrow_windows_fallback"


def run_processing_pipeline(
    input_path: Path | str,
    output_dir: Path | str,
    schema_name: str = "synthetic",
    max_rows: int | None = None,
    master: str = "local[*]",
) -> dict[str, Any]:
    """Execute the full Module 2 PySpark pipeline end to end.

    Returns a dictionary of verified runtime metrics and saved output paths.
    """
    start_time = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spark = create_spark_session(app_name="AdPulse-Processing", master=master)
    try:
        raw_df = read_impressions_spark(
            spark=spark,
            file_path=input_path,
            schema_name=schema_name,
            max_rows=max_rows,
        )
        raw_rows = raw_df.count()

        # Cache once because we reuse `processed_df` for count, write, and multiple aggregations.
        processed_df = clean_and_transform_spark(raw_df, schema_name=schema_name).cache()
        processed_rows = processed_df.count()
        dropped_rows = raw_rows - processed_rows
        partitions = processed_df.rdd.getNumPartitions()

        processed_path = out_dir / "processed_impressions.parquet"
        write_mode = write_parquet_safe(processed_df, processed_path)

        aggregations = compute_aggregations_spark(processed_df, schema_name=schema_name)
        saved_aggregations: dict[str, str] = {}
        overall_metrics: dict[str, Any] = {}

        for agg_name, agg_df in aggregations.items():
            agg_path = out_dir / f"agg_{agg_name}.parquet"
            write_parquet_safe(agg_df, agg_path)
            saved_aggregations[agg_name] = str(agg_path)
            if agg_name == "overall":
                row = agg_df.collect()[0]
                overall_metrics = {
                    "impressions": int(row["impressions"]),
                    "clicks": int(row["clicks"]),
                    "ctr": float(row["ctr"]),
                    "data_source": str(row["data_source"]),
                }

        processed_df.unpersist()
        elapsed_seconds = time.perf_counter() - start_time

        return {
            "schema_name": schema_name,
            "input_path": str(input_path),
            "output_dir": str(out_dir),
            "processed_path": str(processed_path),
            "saved_aggregations": saved_aggregations,
            "raw_rows": int(raw_rows),
            "processed_rows": int(processed_rows),
            "dropped_rows": int(dropped_rows),
            "partitions": int(partitions),
            "write_mode": write_mode,
            "spark_version": spark.version,
            "elapsed_seconds": round(elapsed_seconds, 2),
            "overall": overall_metrics,
        }
    finally:
        spark.stop()
        logger.info("Stopped SparkSession cleanly.")
