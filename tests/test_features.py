"""Unit tests for Phase 4: leakage-free feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    HistoricalCTREncoder,
    add_row_level_features,
    build_preprocessor,
    chronological_split,
    prepare_feature_splits,
)
from src.ingestion.synthetic_generator import generate_synthetic_impressions


def test_chronological_split_preserves_time_order() -> None:
    df = generate_synthetic_impressions(num_rows=100, seed=42, missing_rate=0.0)
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    train_df, val_df, test_df = chronological_split(shuffled, schema_name="synthetic")
    assert len(train_df) == 70
    assert len(val_df) == 15
    assert len(test_df) == 15
    assert train_df["timestamp"].max() <= val_df["timestamp"].min()
    assert val_df["timestamp"].max() <= test_df["timestamp"].min()


def test_historical_ctr_encoder_has_zero_leakage() -> None:
    train_df = pd.DataFrame(
        {
            "campaign_id": ["cmp_1", "cmp_1", "cmp_2", "cmp_1"],
            "click": [1, 0, 1, 1],
        }
    )
    encoder = HistoricalCTREncoder(columns=("campaign_id",), smoothing=10.0, default_prior=0.1)
    encoded_train = encoder.fit_transform(train_df)

    # Row 0 has zero prior rows -> hist_imp=0, uses default_prior=0.1.
    assert encoded_train.loc[0, "hist_imp_campaign_id"] == 0.0
    assert encoded_train.loc[0, "hist_ctr_campaign_id"] == pytest.approx(0.1)

    # Row 1 sees ONLY row 0 (1 imp, 1 click for cmp_1; global prior = 1/1 = 1.0).
    assert encoded_train.loc[1, "hist_imp_campaign_id"] == 1.0
    assert encoded_train.loc[1, "hist_ctr_campaign_id"] == pytest.approx((1.0 + 10.0 * 1.0) / 11.0)

    # Flipping row 3's label must NOT change rows 0, 1, 2, or even row 3's own feature!
    train_flipped = train_df.copy()
    train_flipped.loc[3, "click"] = 0
    encoded_flipped = HistoricalCTREncoder(
        columns=("campaign_id",), smoothing=10.0, default_prior=0.1
    ).fit_transform(train_flipped)
    pd.testing.assert_series_equal(
        encoded_train["hist_ctr_campaign_id"],
        encoded_flipped["hist_ctr_campaign_id"],
    )

    # On test data, flipping test labels must NOT change test features at all.
    test_a = pd.DataFrame({"campaign_id": ["cmp_1", "unseen_cmp"], "click": [0, 0]})
    test_b = pd.DataFrame({"campaign_id": ["cmp_1", "unseen_cmp"], "click": [1, 1]})
    out_a = encoder.transform(test_a)
    out_b = encoder.transform(test_b)
    pd.testing.assert_frame_equal(
        out_a[["hist_ctr_campaign_id", "hist_imp_campaign_id"]],
        out_b[["hist_ctr_campaign_id", "hist_imp_campaign_id"]],
    )
    # Unseen category falls back to train global CTR = 3/4 = 0.75.
    assert out_a.loc[1, "hist_imp_campaign_id"] == 0.0
    assert out_a.loc[1, "hist_ctr_campaign_id"] == pytest.approx(0.75)


def test_row_level_features_cyclical_and_interactions() -> None:
    df = generate_synthetic_impressions(num_rows=50, seed=42, missing_rate=0.1)
    feat = add_row_level_features(df, schema_name="synthetic")

    # sin^2 + cos^2 == 1 for cyclical hour encoding.
    unit_circle = feat["hour_sin"] ** 2 + feat["hour_cos"] ** 2
    assert np.allclose(unit_circle, 1.0)
    assert set(feat["is_weekend"].unique()).issubset({0, 1})
    assert set(feat["is_mobile"].unique()).issubset({0, 1})
    assert "device_x_format" in feat.columns
    assert "format_x_position" in feat.columns
    assert "campaign_x_publisher" in feat.columns
    # Missing session_depth stays NaN (no premature global imputation).
    assert feat.loc[feat["session_depth"].isna(), "log_session_depth"].isna().all()


def test_prepare_feature_splits_and_preprocessor_fit_cleanly() -> None:
    df = generate_synthetic_impressions(num_rows=400, seed=42, missing_rate=0.05)
    bundle = prepare_feature_splits(df, schema_name="synthetic", smoothing=20.0)

    assert len(bundle["X_train"]) == 280
    assert len(bundle["X_val"]) == 60
    assert len(bundle["X_test"]) == 60

    pre = build_preprocessor(
        numeric_features=bundle["numeric_features"],
        categorical_features=bundle["categorical_features"],
        scale_numeric=True,
        min_category_frequency=2,
    )
    X_train_t = pre.fit_transform(bundle["X_train"])
    X_test_t = pre.transform(bundle["X_test"])
    assert X_train_t.shape[0] == 280
    assert X_test_t.shape[0] == 60
    assert X_train_t.shape[1] == X_test_t.shape[1]
