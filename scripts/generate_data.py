"""CLI script to generate and validate a synthetic AdPulse impression dataset.

Example usage (from repository root):
    python -m scripts.generate_data
    python -m scripts.generate_data --rows 10000 --seed 7 --missing-rate 0.03
"""

import argparse
import logging
from pathlib import Path

from src.config import load_config, resolve_path
from src.ingestion.loader import clean_ingested_data, load_csv
from src.ingestion.synthetic_generator import (
    generate_synthetic_impressions,
    save_synthetic_dataset,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate a labeled synthetic CTR dataset for development/testing."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Number of synthetic rows to generate (defaults to config value).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (defaults to config value).",
    )
    parser.add_argument(
        "--missing-rate",
        type=float,
        default=0.02,
        help="Fraction of nulls injected into optional columns (default: 0.02).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV path (defaults to data.synthetic_path in config.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    """Generate, save, reload, validate, and summarize synthetic impressions."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    config = load_config()
    args = parse_args()

    num_rows = args.rows if args.rows is not None else int(config["data"]["default_subset_rows"])
    seed = args.seed if args.seed is not None else int(config["project"]["random_seed"])
    output_path: Path = (
        resolve_path(args.output)
        if args.output is not None
        else resolve_path(config["data"]["synthetic_path"])
    )

    print("=== AdPulse Synthetic Data Generator (DEVELOPMENT/TESTING DATA ONLY) ===")
    df = generate_synthetic_impressions(
        num_rows=num_rows,
        seed=seed,
        missing_rate=args.missing_rate,
    )
    saved_path = save_synthetic_dataset(df, output_path)

    # Round-trip test: reload from disk, validate schema, and run safe cleaning.
    loaded_df, report = load_csv(
        file_path=saved_path,
        schema_name="synthetic",
        raise_on_validation_error=True,
    )
    cleaned_df = clean_ingested_data(loaded_df, schema_name="synthetic")

    ctr_percent = cleaned_df["click"].mean() * 100.0
    print(report.format_summary())
    print(f"Saved file: {saved_path}")
    print(
        f"Data source label: {cleaned_df['data_source'].unique().tolist()} "
        f"| Rows after cleaning: {len(cleaned_df):,} "
        f"| Clicks: {int(cleaned_df['click'].sum()):,} "
        f"| Observed CTR: {ctr_percent:.4f}%"
    )


if __name__ == "__main__":
    main()
