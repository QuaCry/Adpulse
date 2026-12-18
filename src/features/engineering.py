"""Module 3: Leakage-free feature engineering for CTR prediction.

Key principles:
1. Chronological split (70% train / 15% val / 15% test) so models are evaluated
   on *future* impressions, never randomly shuffled past/future rows.
2. Row-level features (cyclical hour, weekend, interaction keys, log depth)
   depend only on the single impression record.
3. Historical CTR features (`HistoricalCTREncoder`) use strictly *past* rows:
   - During `fit_transform(train_df)`: strictly expanding causal prior
     (cumulative clicks/impressions from rows strictly BEFORE row `i`),
     smoothed with a causal global prior.
   - During `transform(df)` on val/test/inference: frozen counts learned ONLY
     from `train_df`; target labels of val/test are never read.
4. Numeric imputation/scaling and One-Hot Encoding are built inside a
   Scikit-learn `ColumnTransformer` fit only on `X_train`.
"""

from dataclasses import dataclass, field
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ingestion.schema import CRITEO_CAT_COLUMNS, CRITEO_INT_COLUMNS, get_schema

logger = logging.getLogger(__name__)

# Columns selected for synthetic CTR modeling.
SYNTHETIC_NUMERIC_FEATURES: tuple[str, ...] = (
    "session_depth",
    "session_depth_is_missing",
    "log_session_depth",
    "event_hour",
    "day_of_week",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "is_evening_peak",
    "is_mobile",
)

SYNTHETIC_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "campaign_id",
    "publisher_id",
    "device_type",
    "os",
    "browser",
    "country",
    "ad_format",
    "ad_slot_position",
    "device_x_format",
    "format_x_position",
    "campaign_x_publisher",
)

SYNTHETIC_HIST_CTR_COLUMNS: tuple[str, ...] = (
    "campaign_id",
    "publisher_id",
    "device_type",
    "ad_format",
    "ad_slot_position",
    "campaign_x_publisher",
)

# Illustrative subset for Criteo historical encoding if Criteo data is loaded.
CRITEO_HIST_CTR_COLUMNS: tuple[str, ...] = ("C1", "C6", "C14", "C17", "C20")


@dataclass
class HistoricalCTREncoder:
    """Bayesian-smoothed, leakage-free historical CTR and impression-count encoder.

    Smoothing formula prevents small-sample overfitting:
        smoothed_ctr = (prior_clicks + smoothing * global_prior) / (prior_imps + smoothing)

    For example, a brand-new campaign with 1 click out of 1 impression would have
    raw CTR = 100%. With smoothing=20 and global_prior=0.05, its smoothed CTR is
    (1 + 20 * 0.05) / (1 + 20) = 9.5%.
    """

    columns: tuple[str, ...]
    target_column: str = "click"
    smoothing: float = 20.0
    default_prior: float = 0.05
    global_ctr_: float = field(init=False, default=0.05)
    stats_: dict[str, dict[str, tuple[float, float]]] = field(init=False, default_factory=dict)

    def _generated_columns(self) -> list[str]:
        cols: list[str] = []
        for col in self.columns:
            cols.append(f"hist_ctr_{col}")
            cols.append(f"hist_imp_{col}")
        return cols

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Compute strictly causal expanding historical CTR features on train_df.

        Row `i` uses ONLY rows `0 .. i-1` (never row `i` itself or future rows).
        Afterward, saves the full train_df aggregates for val/test/inference.
        """
        if self.target_column not in train_df.columns:
            raise ValueError(f"Target column '{self.target_column}' missing from train_df.")

        df = train_df.copy()
        y = df[self.target_column].astype(float)
        n = len(df)

        if n == 0:
            raise ValueError("Cannot fit HistoricalCTREncoder on an empty DataFrame.")

        # Causal global prior for row `i`: mean click rate across rows 0..i-1.
        cum_global_clicks = y.cumsum() - y
        cum_global_imps = np.arange(n, dtype=float)
        causal_global_prior = np.where(
            cum_global_imps > 0,
            cum_global_clicks.to_numpy() / np.maximum(cum_global_imps, 1.0),
            self.default_prior,
        )

        # Save frozen global CTR for val/test/live prediction.
        self.global_ctr_ = float(y.mean())
        self.stats_ = {}

        for col in self.columns:
            keys = df[col].fillna("unknown").astype(str)
            # Group cumulative counts & sums strictly BEFORE the current row.
            prior_imps = keys.groupby(keys).cumcount().to_numpy(dtype=float)
            prior_clicks = (
                y.groupby(keys).cumsum().to_numpy(dtype=float) - y.to_numpy(dtype=float)
            )

            smoothed_ctr = (prior_clicks + self.smoothing * causal_global_prior) / (
                prior_imps + self.smoothing
            )
            df[f"hist_ctr_{col}"] = smoothed_ctr
            df[f"hist_imp_{col}"] = prior_imps

            # Store full training-set aggregates for frozen transform().
            grouped = pd.DataFrame({"key": keys, "click": y}).groupby("key")["click"].agg(
                ["count", "sum"]
            )
            self.stats_[col] = {
                str(idx): (float(row["count"]), float(row["sum"]))
                for idx, row in grouped.iterrows()
            }

        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply frozen training-set historical CTR statistics to unseen data.

        Never reads `click` from `df`, guaranteeing zero target leakage on
        validation, test, or live inference rows.
        """
        if not self.stats_:
            raise RuntimeError("HistoricalCTREncoder must be fit before calling transform().")

        out = df.copy()
        for col in self.columns:
            lookup = self.stats_.get(col, {})
            keys = out[col].fillna("unknown").astype(str)
            imps = np.empty(len(out), dtype=float)
            clicks = np.empty(len(out), dtype=float)

            for i, key in enumerate(keys):
                pair = lookup.get(key)
                if pair is None:
                    imps[i] = 0.0
                    clicks[i] = 0.0
                else:
                    imps[i], clicks[i] = pair

            out[f"hist_ctr_{col}"] = (clicks + self.smoothing * self.global_ctr_) / (
                imps + self.smoothing
            )
            out[f"hist_imp_{col}"] = imps

        return out

    def get_lookup_payload(self) -> dict:
        """Serialize encoder parameters cleanly for dashboard/inference reuse."""
        return {
            "columns": list(self.columns),
            "smoothing": self.smoothing,
            "global_ctr": self.global_ctr_,
            "stats": self.stats_,
        }


def chronological_split(
    df: pd.DataFrame,
    schema_name: str = "synthetic",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split impressions in time order into (train, validation, test) sets.

    Using time order simulates predicting future ad clicks from past data.
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be strictly between 0 and 1.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0.")

    ordered = df.copy()
    if schema_name == "synthetic" and "timestamp" in ordered.columns:
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"])
        sort_cols = ["timestamp"]
        if "impression_id" in ordered.columns:
            sort_cols.append("impression_id")
        ordered = ordered.sort_values(sort_cols).reset_index(drop=True)
    else:
        ordered = ordered.reset_index(drop=True)

    n = len(ordered)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_df = ordered.iloc[:train_end].copy().reset_index(drop=True)
    val_df = ordered.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = ordered.iloc[val_end:].copy().reset_index(drop=True)

    logger.info(
        "Chronological split [%s]: train=%s | val=%s | test=%s",
        schema_name,
        f"{len(train_df):,}",
        f"{len(val_df):,}",
        f"{len(test_df):,}",
    )
    return train_df, val_df, test_df


def add_row_level_features(df: pd.DataFrame, schema_name: str = "synthetic") -> pd.DataFrame:
    """Create deterministic, single-row features (safe before or after splitting)."""
    schema = get_schema(schema_name)
    out = df.copy()

    if schema.name == "synthetic":
        if "timestamp" in out.columns:
            ts = pd.to_datetime(out["timestamp"])
            if "event_hour" not in out.columns:
                out["event_hour"] = ts.dt.hour.astype(int)
            if "day_of_week" not in out.columns:
                # Match Spark dayofweek convention: 1=Sunday, 7=Saturday.
                out["day_of_week"] = ((ts.dt.dayofweek + 1) % 7) + 1
            if "is_weekend" not in out.columns:
                out["is_weekend"] = out["day_of_week"].isin([1, 7]).astype(int)

        # Cyclical encoding so Logistic Regression knows hour 23 is next to hour 0.
        hour = out["event_hour"].astype(float)
        out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        out["is_evening_peak"] = ((hour >= 18) & (hour <= 22)).astype(int)

        # Ensure numeric session_depth helpers exist cleanly (no global imputation).
        depth = pd.to_numeric(out["session_depth"], errors="coerce")
        out["session_depth"] = depth
        if "session_depth_is_missing" not in out.columns:
            out["session_depth_is_missing"] = depth.isna().astype(int)
        out["log_session_depth"] = np.where(
            depth.notna() & (depth >= 0),
            np.log1p(np.maximum(depth.fillna(0.0), 0.0)),
            np.nan,
        )

        # Device flag and interaction categoricals.
        device = out["device_type"].fillna("unknown").astype(str).str.strip().str.lower()
        ad_format = out["ad_format"].fillna("unknown").astype(str).str.strip().str.lower()
        slot_pos = out["ad_slot_position"].fillna("unknown").astype(str).str.strip().str.lower()
        campaign = out["campaign_id"].fillna("unknown").astype(str).str.strip().str.lower()
        publisher = out["publisher_id"].fillna("unknown").astype(str).str.strip().str.lower()

        out["is_mobile"] = (device == "mobile").astype(int)
        out["device_x_format"] = device + "__" + ad_format
        out["format_x_position"] = ad_format + "__" + slot_pos
        out["campaign_x_publisher"] = campaign + "__" + publisher
    else:
        # Criteo real-world schema: I1-I13 numeric + missing flags + log1p transform.
        for col in CRITEO_INT_COLUMNS:
            values = pd.to_numeric(out[col], errors="coerce")
            out[col] = values
            out[f"{col}_is_missing"] = values.isna().astype(int)
            out[f"log_{col}"] = np.where(
                values.notna() & (values >= 0),
                np.log1p(np.maximum(values.fillna(0.0), 0.0)),
                np.nan,
            )
        for col in CRITEO_CAT_COLUMNS:
            out[col] = out[col].fillna("unknown").astype(str).str.strip().str.lower()

    return out


def get_feature_columns(schema_name: str = "synthetic") -> tuple[list[str], list[str], tuple[str, ...]]:
    """Return (numeric_features, categorical_features, hist_ctr_source_columns)."""
    schema = get_schema(schema_name)
    if schema.name == "synthetic":
        hist_cols = SYNTHETIC_HIST_CTR_COLUMNS
        hist_features = [f"hist_ctr_{c}" for c in hist_cols] + [f"hist_imp_{c}" for c in hist_cols]
        return list(SYNTHETIC_NUMERIC_FEATURES) + hist_features, list(SYNTHETIC_CATEGORICAL_FEATURES), hist_cols

    hist_cols = CRITEO_HIST_CTR_COLUMNS
    numeric_cols = (
        list(CRITEO_INT_COLUMNS)
        + [f"{c}_is_missing" for c in CRITEO_INT_COLUMNS]
        + [f"log_{c}" for c in CRITEO_INT_COLUMNS]
        + [f"hist_ctr_{c}" for c in hist_cols]
        + [f"hist_imp_{c}" for c in hist_cols]
    )
    return numeric_cols, list(CRITEO_CAT_COLUMNS), hist_cols


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
    min_category_frequency: int = 10,
) -> ColumnTransformer:
    """Create an unfitted Scikit-learn ColumnTransformer for model pipelines.

    - Numeric: median imputation (fit on train only) + optional StandardScaler
      (recommended for Logistic Regression; optional for tree models).
    - Categorical: constant "unknown" imputation + OneHotEncoder ignoring unseen
      categories at inference time.
    """
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_category_frequency,
                    sparse_output=True,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), numeric_features),
            ("cat", cat_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def prepare_feature_splits(
    df: pd.DataFrame,
    schema_name: str = "synthetic",
    smoothing: float = 20.0,
) -> dict:
    """Build leakage-free train/validation/test feature tables from processed data."""
    numeric_cols, cat_cols, hist_cols = get_feature_columns(schema_name)

    featured_df = add_row_level_features(df, schema_name=schema_name)
    train_raw, val_raw, test_raw = chronological_split(featured_df, schema_name=schema_name)

    encoder = HistoricalCTREncoder(columns=hist_cols, smoothing=smoothing)
    train_df = encoder.fit_transform(train_raw)
    val_df = encoder.transform(val_raw)
    test_df = encoder.transform(test_raw)

    feature_cols = numeric_cols + cat_cols
    return {
        "schema_name": schema_name,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "X_train": train_df[feature_cols],
        "y_train": train_df["click"].astype(int).to_numpy(),
        "X_val": val_df[feature_cols],
        "y_val": val_df["click"].astype(int).to_numpy(),
        "X_test": test_df[feature_cols],
        "y_test": test_df["click"].astype(int).to_numpy(),
        "numeric_features": numeric_cols,
        "categorical_features": cat_cols,
        "feature_columns": feature_cols,
        "hist_encoder": encoder,
    }
