"""CLI script to run Module 2 (PySpark cleaning, transforms, and aggregations).

Example usage (from repository root):
    python -m scripts.run_processing
    python -m scripts.run_processing --schema criteo --input data/raw/train.txt --max-rows 50000
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve_path
from src.processing.pipeline import run_processing_pipeline


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the PySpark processing job."""
    parser = argparse.ArgumentParser(
        description="Run AdPulse PySpark data processing and aggregations locally."
    )
    parser.add_argument(
        "--schema",
        choices=("synthetic", "criteo"),
        default=None,
        help="Input dataset schema (defaults to data.source_mode in config.yaml).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to raw CSV/TSV dataset (defaults to config path for chosen schema).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for processed Parquet outputs (defaults to data.processed_dir).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row limit (useful for testing on a manageable Criteo subset).",
    )
    parser.add_argument(
        "--master",
        type=str,
        default="local[*]",
        help="Spark master URL (default: local[*]).",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the PySpark processing pipeline and display verified summaries."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    config = load_config()
    args = parse_args()

    schema_name = args.schema if args.schema is not None else config["data"]["source_mode"]
    if args.input is not None:
        input_path: Path = resolve_path(args.input)
    elif schema_name == "criteo":
        input_path = resolve_path(config["data"]["raw_criteo_path"])
    else:
        input_path = resolve_path(config["data"]["synthetic_path"])

    output_dir: Path = (
        resolve_path(args.output_dir)
        if args.output_dir is not None
        else resolve_path(config["data"]["processed_dir"])
    )

    print("=== AdPulse PySpark Processing Pipeline (LOCAL MODE) ===")
    if schema_name == "synthetic":
        print("NOTE: Processing SYNTHETIC development/testing data (not real-world ad traffic).")
    print("LIMITATION: Local mode demonstrates PySpark APIs on one machine, not cluster scale.\n")

    summary = run_processing_pipeline(
        input_path=input_path,
        output_dir=output_dir,
        schema_name=schema_name,
        max_rows=args.max_rows,
        master=args.master,
    )

    overall = summary["overall"]
    print(f"Spark version:    {summary['spark_version']} ({args.master})")
    print(f"Partitions:       {summary['partitions']}")
    print(f"Write mode:       {summary['write_mode']}")
    print(f"Raw rows:         {summary['raw_rows']:,}")
    print(f"Processed rows:   {summary['processed_rows']:,}")
    print(f"Dropped rows:     {summary['dropped_rows']:,}")
    print(
        f"Overall clicks:   {overall['clicks']:,} / {overall['impressions']:,} "
        f"(CTR = {overall['ctr'] * 100:.4f}%)"
    )
    print(f"Elapsed time:     {summary['elapsed_seconds']:.2f}s")
    print(f"Processed output: {summary['processed_path']}")

    # Preview device or C1 aggregation from the actual saved Parquet output.
    preview_key = "by_device" if "by_device" in summary["saved_aggregations"] else "by_c1"
    preview_path = summary["saved_aggregations"][preview_key]
    preview_df = pd.read_parquet(preview_path)
    preview_df["ctr_pct"] = (preview_df["ctr"] * 100).round(4)
    print(f"\nPreview ({preview_key}):")
    print(preview_df.drop(columns=["ctr"]).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
