"""One-command end-to-end runner for the AdPulse pipeline.

Runs:
1. Synthetic data generation (unless --skip-generate or --schema criteo)
2. PySpark cleaning, transforms, and aggregations
3. Leakage-free feature engineering + ML training, evaluation & model saving

Example usage:
    python -m scripts.run_pipeline
    python -m scripts.run_pipeline --rows 25000
    python -m scripts.run_pipeline --schema criteo --input data/raw/train.txt --max-rows 50000
"""

import argparse
import logging

import pandas as pd

from src.config import load_config, resolve_path
from src.ingestion.synthetic_generator import (
    generate_synthetic_impressions,
    save_synthetic_dataset,
)
from src.models.train import train_and_evaluate_models
from src.processing.pipeline import run_processing_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full AdPulse pipeline end to end.")
    parser.add_argument("--schema", choices=("synthetic", "criteo"), default="synthetic")
    parser.add_argument("--input", type=str, default=None, help="Optional raw input CSV/TSV path.")
    parser.add_argument("--rows", type=int, default=None, help="Synthetic rows to generate.")
    parser.add_argument("--max-rows", type=int, default=None, help="Row limit for PySpark read.")
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Reuse existing synthetic CSV instead of regenerating it.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    config = load_config()
    args = parse_args()
    seed = int(config["project"]["random_seed"])
    processed_dir = resolve_path(config["data"]["processed_dir"])
    models_dir = resolve_path(config["models"]["artifacts_dir"])

    if args.schema == "synthetic":
        input_path = (
            resolve_path(args.input)
            if args.input
            else resolve_path(config["data"]["synthetic_path"])
        )
        if not args.skip_generate or not input_path.exists():
            num_rows = args.rows if args.rows is not None else int(config["data"]["default_subset_rows"])
            print(f"[1/3] Generating {num_rows:,} synthetic impressions (seed={seed})...")
            syn_df = generate_synthetic_impressions(num_rows=num_rows, seed=seed)
            save_synthetic_dataset(syn_df, input_path)
        else:
            print(f"[1/3] Reusing existing synthetic dataset: {input_path}")
    else:
        input_path = (
            resolve_path(args.input)
            if args.input
            else resolve_path(config["data"]["raw_criteo_path"])
        )
        print(f"[1/3] Using real Criteo input: {input_path}")

    print("[2/3] Running PySpark cleaning, transforms, and aggregations (local mode)...")
    spark_summary = run_processing_pipeline(
        input_path=input_path,
        output_dir=processed_dir,
        schema_name=args.schema,
        max_rows=args.max_rows,
    )
    print(
        f"      Processed {spark_summary['processed_rows']:,} rows in "
        f"{spark_summary['elapsed_seconds']:.2f}s "
        f"(CTR={spark_summary['overall']['ctr']*100:.4f}%, mode={spark_summary['write_mode']})"
    )

    print("[3/3] Training and evaluating Logistic Regression, Random Forest, and LightGBM...")
    processed_df = pd.read_parquet(spark_summary["processed_path"])
    results = train_and_evaluate_models(
        df=processed_df,
        models_dir=models_dir,
        schema_name=args.schema,
        random_seed=seed,
    )
    best_key = results["metadata"]["best_model"]
    best_test = results["models"][best_key]["test"]
    print(
        f"      Best model (lowest val Log Loss): {best_key} | "
        f"test Log Loss={best_test['log_loss']:.5f} | "
        f"ROC-AUC={best_test['roc_auc']:.5f} | "
        f"PR-AUC={best_test['pr_auc']:.5f} | "
        f"Brier={best_test['brier_score']:.5f}"
    )
    print("\nPipeline complete! Launch the dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()
