"""CLI script to train and evaluate Module 4 CTR prediction models.

Example usage:
    python -m scripts.train_models
    python -m scripts.train_models --input data/processed/processed_impressions.parquet
"""

import argparse
import logging

import pandas as pd

from src.config import load_config, resolve_path
from src.models.train import train_and_evaluate_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare AdPulse CTR models.")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to processed Parquet file (defaults to data/processed/processed_impressions.parquet).",
    )
    parser.add_argument(
        "--schema",
        choices=("synthetic", "criteo"),
        default=None,
        help="Dataset schema (defaults to config data.source_mode).",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Directory to save model artifacts and metrics JSON.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    config = load_config()
    args = parse_args()

    processed_path = (
        resolve_path(args.input)
        if args.input
        else resolve_path(config["data"]["processed_dir"]) / "processed_impressions.parquet"
    )
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run `python -m scripts.run_processing` first."
        )

    schema_name = args.schema if args.schema else config["data"]["source_mode"]
    models_dir = (
        resolve_path(args.models_dir)
        if args.models_dir
        else resolve_path(config["models"]["artifacts_dir"])
    )
    seed = int(config["project"]["random_seed"])

    df = pd.read_parquet(processed_path)
    print(f"=== AdPulse Model Training [{schema_name}] ===")
    print(f"Loaded {len(df):,} processed rows from {processed_path}")
    if "data_source" in df.columns and "synthetic" in df["data_source"].astype(str).unique():
        print("NOTE: Metrics below are on SYNTHETIC development data, not real-world ad traffic.\n")

    results = train_and_evaluate_models(
        df=df,
        models_dir=models_dir,
        schema_name=schema_name,
        random_seed=seed,
    )

    rows = []
    baseline = results["naive_baseline"]["test"]
    rows.append(
        {
            "Model": results["naive_baseline"]["display_name"],
            "ROC-AUC": baseline["roc_auc"],
            "PR-AUC": baseline["pr_auc"],
            "Log Loss": baseline["log_loss"],
            "Precision": baseline["precision"],
            "Recall": baseline["recall"],
            "F1": baseline["f1"],
            "Accuracy": baseline["accuracy"],
            "Time (s)": 0.0,
        }
    )
    for key, info in results["models"].items():
        t = info["test"]
        label = info["display_name"] + (" *" if key == results["metadata"]["best_model"] else "")
        rows.append(
            {
                "Model": label,
                "ROC-AUC": t["roc_auc"],
                "PR-AUC": t["pr_auc"],
                "Log Loss": t["log_loss"],
                "Precision": t["precision"],
                "Recall": t["recall"],
                "F1": t["f1"],
                "Accuracy": t["accuracy"],
                "Time (s)": info["training_time_seconds"],
            }
        )

    comparison = pd.DataFrame(rows)
    print("Held-out Test Set Comparison (* = selected by lowest validation Log Loss):")
    print(comparison.to_string(index=False))
    print(f"\nSaved artifacts and metrics to {models_dir}")


if __name__ == "__main__":
    main()
