"""Unit and integration tests for Phase 5: model training and inference."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion.schema import CRITEO_CAT_COLUMNS, CRITEO_COLUMNS, CRITEO_INT_COLUMNS
from src.ingestion.synthetic_generator import generate_synthetic_impressions
from src.models.predict import predict_single_impression
from src.models.train import train_and_evaluate_models


def test_train_evaluate_and_predict_end_to_end(tmp_path: Path) -> None:
    df = generate_synthetic_impressions(num_rows=1500, seed=42, missing_rate=0.03)
    models_dir = tmp_path / "models"

    results = train_and_evaluate_models(
        df=df,
        models_dir=models_dir,
        schema_name="synthetic",
        random_seed=42,
        smoothing=15.0,
        min_category_frequency=5,
    )

    assert set(results["models"].keys()) == {"logistic_regression", "random_forest", "lightgbm"}
    assert results["metadata"]["best_model"] in results["models"]
    assert (models_dir / "metrics.json").exists()
    assert (models_dir / "metadata.json").exists()
    assert (models_dir / "historical_ctr_encoder.joblib").exists()

    for key, info in results["models"].items():
        assert (models_dir / f"{key}.joblib").exists()
        t = info["test"]
        assert 0.0 <= t["roc_auc"] <= 1.0
        assert 0.0 <= t["pr_auc"] <= 1.0
        assert t["log_loss"] > 0.0
        assert 0.0 <= t["brier_score"] <= 1.0
        assert len(t["roc_curve"]["x"]) > 0
        assert len(t["calibration_curve"]["mean_predicted"]) >= 1
        assert len(info["top_features"]) > 0

    # Inference on a brand-new impression (including unseen campaign ID) must work cleanly.
    prediction = predict_single_impression(
        impression={
            "timestamp": "2026-12-01 20:15:00",
            "campaign_id": "cmp_999",
            "publisher_id": "pub_001",
            "device_type": "mobile",
            "os": "android",
            "browser": "chrome",
            "country": "US",
            "ad_format": "interstitial",
            "ad_slot_position": "top",
            "session_depth": 1.0,
        },
        models_dir=models_dir,
    )
    assert 0.0 <= prediction["click_probability"] <= 1.0
    assert prediction["predicted_click"] in {0, 1}
    assert prediction["historical_context"]["hist_imp_campaign_id"] == pytest.approx(0.0)


def test_criteo_schema_train_and_predict_end_to_end(tmp_path: Path) -> None:
    """Verify the feature engineering + ML pipeline works cleanly on Criteo schema."""
    rng = np.random.default_rng(7)
    n = 400
    data: dict[str, object] = {}
    int_i1 = rng.integers(0, 50, size=n).astype(float)
    for col in CRITEO_INT_COLUMNS:
        vals = rng.integers(0, 20, size=n).astype(float)
        vals[rng.random(n) < 0.1] = np.nan
        data[col] = vals
    data["I1"] = int_i1
    # Ensure I2 can include negative values as in real Criteo data.
    data["I2"] = rng.integers(-5, 20, size=n).astype(float)
    for col in CRITEO_CAT_COLUMNS:
        data[col] = rng.choice(["a1b2c3d4", "deadbeef", "cafebabe", "unknown"], size=n)

    prob = 1.0 / (1.0 + np.exp(-(-2.5 + 0.04 * int_i1)))
    data["click"] = rng.binomial(1, prob).astype(int)
    df = pd.DataFrame(data, columns=list(CRITEO_COLUMNS))
    df["data_source"] = "criteo"

    models_dir = tmp_path / "criteo_models"
    results = train_and_evaluate_models(
        df=df,
        models_dir=models_dir,
        schema_name="criteo",
        random_seed=7,
        smoothing=10.0,
        min_category_frequency=3,
    )
    assert results["metadata"]["schema_name"] == "criteo"
    assert results["metadata"]["data_source"] == ["criteo"]

    sample_row = df.iloc[0].drop(labels=["click", "data_source"]).to_dict()
    pred = predict_single_impression(sample_row, models_dir=models_dir)
    assert 0.0 <= pred["click_probability"] <= 1.0
