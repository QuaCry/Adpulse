"""Module 4: CTR model training, evaluation, comparison, and artifact persistence.

Trains three models on the same leakage-free chronological split:
1. Logistic Regression (calibrated linear baseline)
2. Random Forest (bagged decision-tree comparison)
3. LightGBM (gradient-boosted trees with validation early stopping)

Also records a naive "always predict 0 / mean CTR" baseline so we can show
experimentally why accuracy alone is misleading when clicks are rare.
Model selection uses VALIDATION Log Loss (keeping the test set unbiased).
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import joblib
from lightgbm import LGBMClassifier, early_stopping
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.features.engineering import (
    build_preprocessor,
    prepare_feature_splits,
)

logger = logging.getLogger(__name__)


def _find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick the probability threshold maximizing F1 on the validation set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    # precision_recall_curve returns N+1 prec/recall points for N thresholds.
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_scores = np.divide(
        2.0 * p * r,
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 150) -> dict[str, list[float]]:
    """Downsample curve arrays evenly for compact JSON storage and fast plotting."""
    if len(x) <= max_points:
        return {"x": [round(float(v), 5) for v in x], "y": [round(float(v), 5) for v in y]}
    indices = np.linspace(0, len(x) - 1, num=max_points, dtype=int)
    return {
        "x": [round(float(v), 5) for v in x[indices]],
        "y": [round(float(v), 5) for v in y[indices]],
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    include_curves: bool = False,
) -> dict[str, Any]:
    """Compute CTR-appropriate binary classification and probability metrics."""
    y_prob_clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_clipped >= threshold).astype(int)
    y_pred_05 = (y_prob_clipped >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result: dict[str, Any] = {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_clipped)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob_clipped)), 5),
        "log_loss": round(float(log_loss(y_true, y_prob_clipped, labels=[0, 1])), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob_clipped)), 5),
        "threshold": round(float(threshold), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "default_05_f1": round(float(f1_score(y_true, y_pred_05, zero_division=0)), 5),
        "default_05_recall": round(float(recall_score(y_true, y_pred_05, zero_division=0)), 5),
        "default_05_accuracy": round(float(accuracy_score(y_true, y_pred_05)), 5),
        "mean_predicted_ctr": round(float(y_prob_clipped.mean()), 5),
        "actual_ctr": round(float(y_true.mean()), 5),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    if include_curves:
        fpr, tpr, _ = roc_curve(y_true, y_prob_clipped)
        prec, rec, _ = precision_recall_curve(y_true, y_prob_clipped)
        result["roc_curve"] = _downsample_xy(fpr, tpr)
        result["pr_curve"] = _downsample_xy(rec, prec)
        if np.unique(y_prob_clipped).size >= 2:
            frac_pos, mean_pred = calibration_curve(
                y_true, y_prob_clipped, n_bins=10, strategy="quantile"
            )
            result["calibration_curve"] = {
                "mean_predicted": [round(float(v), 5) for v in mean_pred],
                "fraction_positive": [round(float(v), 5) for v in frac_pos],
            }
        else:
            result["calibration_curve"] = {
                "mean_predicted": [round(float(y_prob_clipped.mean()), 5)],
                "fraction_positive": [round(float(y_true.mean()), 5)],
            }

    return result


def _extract_top_features(pipeline: Pipeline, top_k: int = 20) -> list[dict[str, Any]]:
    """Extract top feature importances (or |coefficients| for Logistic Regression)."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        scores = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return []

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {"feature": str(feature_names[idx]), "importance": round(float(scores[idx]), 5)}
        for idx in top_indices
    ]


def train_and_evaluate_models(
    df: pd.DataFrame,
    models_dir: Path | str,
    schema_name: str = "synthetic",
    random_seed: int = 42,
    smoothing: float = 20.0,
    min_category_frequency: int = 10,
) -> dict[str, Any]:
    """Train, evaluate, compare, and persist Logistic Regression, Random Forest, and LightGBM."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = prepare_feature_splits(df, schema_name=schema_name, smoothing=smoothing)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    numeric_cols = splits["numeric_features"]
    cat_cols = splits["categorical_features"]

    data_source_values = (
        sorted(df["data_source"].dropna().astype(str).unique().tolist())
        if "data_source" in df.columns
        else [schema_name]
    )

    # Naive constant-rate baseline (always predicts training global CTR).
    train_ctr = float(y_train.mean())
    dummy_probs = np.full(shape=len(y_test), fill_value=train_ctr, dtype=float)
    dummy_metrics = evaluate_predictions(y_test, dummy_probs, threshold=0.5, include_curves=False)

    model_results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    # 1. Baseline: Logistic Regression (needs scaled numerics for stable optimization).
    logger.info("Training Logistic Regression baseline...")
    t0 = time.perf_counter()
    lr_pipe = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_cols,
                    cat_cols,
                    scale_numeric=True,
                    min_category_frequency=min_category_frequency,
                ),
            ),
            (
                "model",
                LogisticRegression(max_iter=1000, C=1.0, random_state=random_seed),
            ),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_time = time.perf_counter() - t0
    fitted_pipelines["logistic_regression"] = lr_pipe

    # 2. Comparison: Random Forest.
    logger.info("Training Random Forest comparison model...")
    t0 = time.perf_counter()
    rf_pipe = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_cols,
                    cat_cols,
                    scale_numeric=False,
                    min_category_frequency=min_category_frequency,
                ),
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=20,
                    # Avoid Windows thread-pool conflict with LightGBM's native DLL
                    # when both run in the same Python process.
                    n_jobs=1,
                    random_state=random_seed,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    rf_time = time.perf_counter() - t0
    fitted_pipelines["random_forest"] = rf_pipe

    # 3. Advanced: LightGBM with early stopping strictly on the validation set.
    logger.info("Training LightGBM model with validation early stopping...")
    t0 = time.perf_counter()
    lgbm_preprocessor = build_preprocessor(
        numeric_cols,
        cat_cols,
        scale_numeric=False,
        min_category_frequency=min_category_frequency,
    )
    X_train_lgbm = lgbm_preprocessor.fit_transform(X_train)
    X_val_lgbm = lgbm_preprocessor.transform(X_val)

    lgbm_model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=random_seed,
        # Single-threaded LightGBM avoids Windows OpenMP conflicts and keeps runs deterministic.
        n_jobs=1,
        verbose=-1,
    )
    lgbm_model.fit(
        X_train_lgbm,
        y_train,
        eval_set=[(X_val_lgbm, y_val)],
        callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
    )
    lgbm_pipe = Pipeline(steps=[("preprocessor", lgbm_preprocessor), ("model", lgbm_model)])
    lgbm_time = time.perf_counter() - t0
    fitted_pipelines["lightgbm"] = lgbm_pipe

    training_times = {
        "logistic_regression": round(lr_time, 2),
        "random_forest": round(rf_time, 2),
        "lightgbm": round(lgbm_time, 2),
    }

    display_names = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "lightgbm": "LightGBM",
    }

    # Evaluate each model on validation (threshold tuning + model selection) and test.
    for model_key, pipe in fitted_pipelines.items():
        val_prob = pipe.predict_proba(X_val)[:, 1]
        best_threshold = _find_best_f1_threshold(y_val, val_prob)
        val_metrics = evaluate_predictions(y_val, val_prob, threshold=best_threshold)

        test_prob = pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(
            y_test, test_prob, threshold=best_threshold, include_curves=True
        )

        artifact_path = out_dir / f"{model_key}.joblib"
        joblib.dump(pipe, artifact_path)

        model_results[model_key] = {
            "display_name": display_names[model_key],
            "artifact_path": str(artifact_path),
            "training_time_seconds": training_times[model_key],
            "validation": val_metrics,
            "test": test_metrics,
            "top_features": _extract_top_features(pipe, top_k=20),
        }
        if model_key == "lightgbm":
            model_results[model_key]["best_iteration"] = int(
                getattr(lgbm_model, "best_iteration_", lgbm_model.n_estimators) or lgbm_model.n_estimators
            )

        logger.info(
            "%s | val_log_loss=%.5f | test_roc_auc=%.5f | test_pr_auc=%.5f | "
            "test_log_loss=%.5f | test_f1=%.5f (thr=%.4f) | time=%.2fs",
            display_names[model_key],
            val_metrics["log_loss"],
            test_metrics["roc_auc"],
            test_metrics["pr_auc"],
            test_metrics["log_loss"],
            test_metrics["f1"],
            best_threshold,
            training_times[model_key],
        )

    # Select best model by VALIDATION Log Loss (keeps test set completely unbiased).
    best_model_key = min(
        model_results.keys(),
        key=lambda key: model_results[key]["validation"]["log_loss"],
    )

    # Persist frozen historical CTR encoder for live inference in dashboard/API.
    encoder_path = out_dir / "historical_ctr_encoder.joblib"
    joblib.dump(splits["hist_encoder"], encoder_path)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_name": schema_name,
        "data_source": data_source_values,
        "random_seed": random_seed,
        "historical_ctr_smoothing": smoothing,
        "best_model": best_model_key,
        "selection_criterion": "lowest_validation_log_loss",
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
            "total": int(len(df)),
        },
        "split_ctr": {
            "train": round(float(y_train.mean()), 5),
            "validation": round(float(y_val.mean()), 5),
            "test": round(float(y_test.mean()), 5),
        },
        "numeric_features": numeric_cols,
        "categorical_features": cat_cols,
        "feature_columns": splits["feature_columns"],
    }

    metrics_payload = {
        "metadata": metadata,
        "naive_baseline": {
            "display_name": "Constant Train CTR Baseline",
            "test": dummy_metrics,
        },
        "models": model_results,
    }

    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return metrics_payload
