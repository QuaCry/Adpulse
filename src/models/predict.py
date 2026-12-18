"""Inference helper to score individual impressions with saved AdPulse artifacts."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features.engineering import add_row_level_features


def load_artifacts(models_dir: Path | str, model_name: str | None = None) -> dict[str, Any]:
    """Load saved metadata, metrics, historical CTR encoder, and selected model."""
    directory = Path(models_dir)
    metadata_path = directory / "metadata.json"
    metrics_path = directory / "metrics.json"
    encoder_path = directory / "historical_ctr_encoder.joblib"

    if not metadata_path.exists() or not encoder_path.exists():
        raise FileNotFoundError(
            f"Trained model artifacts not found in {directory}. Run `python -m scripts.train_models` first."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    selected = model_name or metadata["best_model"]
    model_path = directory / f"{selected}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Requested model artifact not found: {model_path}")

    return {
        "model_name": selected,
        "pipeline": joblib.load(model_path),
        "hist_encoder": joblib.load(encoder_path),
        "metadata": metadata,
        "metrics": metrics,
    }


def predict_single_impression(
    impression: dict[str, Any],
    models_dir: Path | str,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Predict calibrated click probability for one advertising impression."""
    artifacts = load_artifacts(models_dir=models_dir, model_name=model_name)
    metadata = artifacts["metadata"]
    schema_name = metadata["schema_name"]

    raw_df = pd.DataFrame([impression])
    featured_df = add_row_level_features(raw_df, schema_name=schema_name)
    encoded_df = artifacts["hist_encoder"].transform(featured_df)

    feature_cols = metadata["feature_columns"]
    X_single = encoded_df[feature_cols]
    prob = float(artifacts["pipeline"].predict_proba(X_single)[0, 1])

    model_info = artifacts["metrics"].get("models", {}).get(artifacts["model_name"], {})
    threshold = float(model_info.get("test", {}).get("threshold", 0.5))

    hist_context = {
        col: round(float(encoded_df.iloc[0][col]), 5)
        for col in encoded_df.columns
        if col.startswith("hist_ctr_") or col.startswith("hist_imp_")
    }

    return {
        "model_name": artifacts["model_name"],
        "data_source": metadata["data_source"],
        "click_probability": prob,
        "threshold": threshold,
        "predicted_click": int(prob >= threshold),
        "historical_context": hist_context,
    }
