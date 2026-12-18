"""Synthetic advertising impression data generator for AdPulse.

IMPORTANT:
- All generated records are explicitly tagged with `data_source = "synthetic"`.
- Synthetic data is strictly for development, testing, and demonstrating the
  full pipeline when the multi-GB Criteo dataset is not yet downloaded.
- Never report metrics from synthetic data as real-world ad-tech results.
"""

from pathlib import Path
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEVICE_TYPES = ("mobile", "desktop", "tablet")
DEVICE_PROBS = (0.62, 0.30, 0.08)

OS_BY_DEVICE = {
    "mobile": (("android", "ios"), (0.65, 0.35)),
    "desktop": (("windows", "macos", "linux"), (0.62, 0.30, 0.08)),
    "tablet": (("ios", "android"), (0.58, 0.42)),
}

BROWSERS = ("chrome", "safari", "edge", "firefox")
BROWSER_PROBS = (0.58, 0.25, 0.10, 0.07)

COUNTRIES = ("US", "IN", "UK", "DE", "CA", "BR")
COUNTRY_PROBS = (0.30, 0.28, 0.12, 0.11, 0.10, 0.09)

AD_FORMATS = ("banner", "native", "video", "interstitial")
AD_FORMAT_PROBS = (0.45, 0.25, 0.20, 0.10)

AD_POSITIONS = ("top", "middle", "bottom", "sidebar")
AD_POSITION_PROBS = (0.28, 0.34, 0.22, 0.16)

# Optional columns where realistic logging dropouts can be injected.
NULLABLE_COLUMNS = ("browser", "country", "session_depth")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically clipped sigmoid mapping log-odds to probabilities in (0, 1)."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _map_effects(values: np.ndarray, mapping: dict[str, float]) -> np.ndarray:
    """Map categorical string values to numeric log-odds weights."""
    return pd.Series(values).map(mapping).to_numpy(dtype=float)


def generate_synthetic_impressions(
    num_rows: int = 50_000,
    seed: int = 42,
    missing_rate: float = 0.02,
    start_date: str = "2026-11-01",
    num_days: int = 30,
    num_campaigns: int = 20,
    num_publishers: int = 15,
) -> pd.DataFrame:
    """Generate a reproducible synthetic impression dataset with realistic CTR signal.

    Clicks are sampled from Bernoulli(p) where `p = sigmoid(log_odds)`. The
    log-odds combine campaign quality, publisher quality, device, ad format,
    position, hour-of-day, ad fatigue (`session_depth`), and small interactions
    so downstream ML models can actually learn non-trivial patterns.

    Args:
        num_rows: Number of impression rows to generate (must be > 0).
        seed: Random seed for full reproducibility.
        missing_rate: Fraction of values to set to NaN in NULLABLE_COLUMNS (0 to 0.5).
        start_date: Start date (UTC ISO string) for generated timestamps.
        num_days: Number of days covered by generated timestamps.
        num_campaigns: Number of distinct synthetic campaign IDs.
        num_publishers: Number of distinct synthetic publisher IDs.

    Returns:
        DataFrame matching SYNTHETIC_SCHEMA, tagged with `data_source="synthetic"`.
    """
    if num_rows <= 0:
        raise ValueError(f"num_rows must be positive, got {num_rows}")
    if not (0.0 <= missing_rate <= 0.5):
        raise ValueError(f"missing_rate must be between 0.0 and 0.5, got {missing_rate}")
    if num_days <= 0:
        raise ValueError(f"num_days must be positive, got {num_days}")
    if num_campaigns <= 0 or num_publishers <= 0:
        raise ValueError("num_campaigns and num_publishers must be positive")

    # Local RNG instance (preferred over global np.random.seed for clean modularity).
    rng = np.random.default_rng(seed)

    # 1. Timestamps sorted chronologically to mimic an event stream.
    start_ts = pd.Timestamp(start_date)
    total_seconds = num_days * 24 * 3600
    offsets_seconds = np.sort(rng.integers(0, total_seconds, size=num_rows))
    timestamps = start_ts + pd.to_timedelta(offsets_seconds, unit="s")
    hours = timestamps.hour.to_numpy()

    # 2. Entity & context features.
    campaign_ids = np.array([f"cmp_{i:03d}" for i in range(1, num_campaigns + 1)])
    publisher_ids = np.array([f"pub_{i:03d}" for i in range(1, num_publishers + 1)])

    campaign_idx = rng.integers(0, num_campaigns, size=num_rows)
    publisher_idx = rng.integers(0, num_publishers, size=num_rows)
    device_type = rng.choice(DEVICE_TYPES, size=num_rows, p=DEVICE_PROBS)

    # Assign realistic OS conditioned on device_type.
    os_col = np.empty(num_rows, dtype=object)
    for device, (os_choices, os_probs) in OS_BY_DEVICE.items():
        mask = device_type == device
        count = int(mask.sum())
        if count > 0:
            os_col[mask] = rng.choice(os_choices, size=count, p=os_probs)

    browser = rng.choice(BROWSERS, size=num_rows, p=BROWSER_PROBS)
    country = rng.choice(COUNTRIES, size=num_rows, p=COUNTRY_PROBS)
    ad_format = rng.choice(AD_FORMATS, size=num_rows, p=AD_FORMAT_PROBS)
    ad_slot_position = rng.choice(AD_POSITIONS, size=num_rows, p=AD_POSITION_PROBS)

    # Session depth (how many ads the user has already seen in this session, >= 1).
    session_depth = rng.geometric(p=0.35, size=num_rows).astype(float)
    session_depth = np.clip(session_depth, 1.0, 20.0)

    # 3. Compute latent click log-odds (base intercept ~ -3.4 gives realistic low CTR).
    campaign_effect = rng.normal(loc=0.0, scale=0.45, size=num_campaigns)
    publisher_effect = rng.normal(loc=0.0, scale=0.35, size=num_publishers)

    device_effect = {"mobile": 0.25, "desktop": 0.0, "tablet": -0.10}
    format_effect = {"banner": -0.25, "native": 0.20, "video": 0.35, "interstitial": 0.50}
    position_effect = {"top": 0.35, "middle": 0.05, "bottom": -0.35, "sidebar": -0.20}
    country_effect = {"US": 0.15, "IN": -0.05, "UK": 0.10, "DE": 0.05, "CA": 0.08, "BR": -0.10}

    # Slight boost during evening browsing hours (18:00–22:59).
    hour_effect = np.where((hours >= 18) & (hours <= 22), 0.28, 0.0)
    hour_effect = hour_effect + np.where((hours >= 2) & (hours <= 5), -0.30, 0.0)

    # Non-linear interaction: mobile + interstitial performs differently than desktop + banner.
    interaction_effect = np.where(
        (device_type == "mobile") & (ad_format == "interstitial"),
        0.45,
        0.0,
    ) + np.where(
        (ad_format == "video") & (ad_slot_position == "top"),
        0.30,
        0.0,
    )

    # Ad fatigue: higher session_depth lowers click propensity.
    fatigue_effect = -0.11 * (session_depth - 1.0)

    # Small random campaign-publisher synergy matrix so tree models can find extra structure.
    synergy = rng.normal(loc=0.0, scale=0.22, size=(num_campaigns, num_publishers))

    log_odds = (
        -3.55
        + campaign_effect[campaign_idx]
        + publisher_effect[publisher_idx]
        + synergy[campaign_idx, publisher_idx]
        + _map_effects(device_type, device_effect)
        + _map_effects(ad_format, format_effect)
        + _map_effects(ad_slot_position, position_effect)
        + _map_effects(country, country_effect)
        + hour_effect
        + interaction_effect
        + fatigue_effect
    )

    click_prob = _sigmoid(log_odds)
    clicks = rng.binomial(n=1, p=click_prob).astype(int)

    df = pd.DataFrame(
        {
            "impression_id": [f"imp_{i:08d}" for i in range(1, num_rows + 1)],
            "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "campaign_id": campaign_ids[campaign_idx],
            "publisher_id": publisher_ids[publisher_idx],
            "device_type": device_type,
            "os": os_col,
            "browser": browser,
            "country": country,
            "ad_format": ad_format,
            "ad_slot_position": ad_slot_position,
            "session_depth": session_depth,
            "click": clicks,
            "data_source": "synthetic",
        }
    )

    # 4. Optionally inject realistic missing values for testing cleaning pipelines.
    if missing_rate > 0.0:
        for col in NULLABLE_COLUMNS:
            null_mask = rng.random(size=num_rows) < missing_rate
            df.loc[null_mask, col] = np.nan

    observed_ctr = float(df["click"].mean())
    logger.info(
        "Generated %s synthetic impressions | clicks=%s | CTR=%.4f%% | missing_rate=%.2f",
        f"{num_rows:,}",
        f"{int(df['click'].sum()):,}",
        observed_ctr * 100.0,
        missing_rate,
    )
    return df


def save_synthetic_dataset(df: pd.DataFrame, output_path: Path | str) -> Path:
    """Save a synthetic DataFrame to CSV, creating parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved synthetic dataset (%s rows) to %s", f"{len(df):,}", path)
    return path
