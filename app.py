"""AdPulse — Advertising Intelligence, CTR Prediction & Analytics Dashboard.

Launch from repository root:
    streamlit run app.py

Every metric, table, chart, and prediction comes directly from real processed
data (`data/processed/` or PostgreSQL) and real trained models (`models/`).
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.charts import (
    bar_ctr_chart,
    bar_volume_chart,
    calibration_comparison_chart,
    campaign_publisher_heatmap,
    confusion_matrix_chart,
    feature_importance_chart,
    line_trend_chart,
    pr_comparison_chart,
    roc_comparison_chart,
)
from src.analytics.database import load_analytics_bundle
from src.config import load_config, resolve_path
from src.models.predict import predict_single_impression

st.set_page_config(
    page_title="AdPulse — CTR Prediction & Analytics",
    page_icon="📊",
    layout="wide",
)

SECTIONS = (
    "Overview",
    "Advertising Analytics",
    "Campaign and Publisher Analysis",
    "Device and Time Analysis",
    "CTR Prediction",
    "Model Evaluation",
    "Data Processing and Data Quality",
)


@st.cache_data(ttl=300)
def cached_analytics(processed_dir_str: str) -> dict[str, Any]:
    """Cache SQL query outputs so switching tabs feels instantaneous."""
    return load_analytics_bundle(processed_dir=Path(processed_dir_str), prefer_postgres=True)


@st.cache_data(ttl=300)
def cached_metrics(metrics_path_str: str) -> dict[str, Any] | None:
    path = Path(metrics_path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=300)
def cached_option_values(processed_parquet_str: str) -> dict[str, list[str]]:
    """Pull real distinct categorical values from processed Parquet for the prediction form."""
    path = Path(processed_parquet_str)
    cols = [
        "campaign_id",
        "publisher_id",
        "device_type",
        "os",
        "browser",
        "country",
        "ad_format",
        "ad_slot_position",
    ]
    df = pd.read_parquet(path, columns=cols)
    return {col: sorted(df[col].dropna().astype(str).unique().tolist()) for col in cols}


def _format_ctr_table(df: pd.DataFrame) -> pd.DataFrame:
    display = df.copy()
    if "ctr" in display.columns:
        display["CTR (%)"] = (display["ctr"] * 100.0).round(3)
        display = display.drop(columns=["ctr"])
    return display


def _render_provenance_banner(bundle: dict[str, Any]) -> None:
    sources = bundle.get("data_source", [])
    backend = bundle.get("backend", "unknown")
    if "synthetic" in sources:
        st.warning(
            "**SYNTHETIC DEVELOPMENT DATA** — Numbers shown here come from AdPulse's "
            "reproducible synthetic impression generator (labeled `data_source = 'synthetic'`), "
            "not real-world advertising traffic. Download Criteo `train.txt` to benchmark real data."
        )
    st.caption(f"Analytics backend: `{backend}` — {bundle.get('notice', '')}")


def render_overview(bundle: dict[str, Any]) -> None:
    st.header("Overview")
    overall = bundle["tables"]["overall"].iloc[0]
    daily = bundle["tables"]["by_date"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Impressions", f"{int(overall['impressions']):,}")
    c2.metric("Total Clicks", f"{int(overall['clicks']):,}")
    c3.metric("Overall CTR", f"{float(overall['ctr']) * 100:.3f}%")
    c4.metric("Campaigns", f"{int(overall['distinct_campaigns']):,}")
    c5.metric("Publishers", f"{int(overall['distinct_publishers']):,}")
    c6.metric("Active Days", f"{int(overall['active_days']):,}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            line_trend_chart(daily, "event_date", "impressions", "Daily Impressions", "Impressions"),
            width="stretch",
        )
    with col_right:
        st.plotly_chart(
            line_trend_chart(
                daily, "event_date", "ctr", "Daily Click-Through Rate (%)", "CTR (%)", scale_pct=True
            ),
            width="stretch",
        )

    st.info(
        "**Scope note:** Revenue and eCPM are intentionally not shown because the "
        "dataset does not include actual revenue columns."
    )


def render_advertising_analytics(bundle: dict[str, Any]) -> None:
    st.header("Advertising Analytics")
    by_format = bundle["tables"]["by_ad_format"]
    by_country = bundle["tables"]["by_country"]
    by_device_format = bundle["tables"]["by_device_format"]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_ctr_chart(by_format, "ad_format", "CTR (%) by Ad Format"),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            bar_ctr_chart(by_country, "country", "CTR (%) by Country"),
            width="stretch",
        )

    st.plotly_chart(
        bar_ctr_chart(
            by_device_format,
            "ad_format",
            "CTR (%) by Device Type and Ad Format",
            color_col="device_type",
        ),
        width="stretch",
    )

    st.subheader("Ad Format Summary Table")
    st.dataframe(_format_ctr_table(by_format), width="stretch", hide_index=True)


def render_campaign_publisher(bundle: dict[str, Any]) -> None:
    st.header("Campaign and Publisher Analysis")
    campaigns = bundle["tables"]["by_campaign"]
    publishers = bundle["tables"]["by_publisher"]
    pairs = bundle["tables"]["by_campaign_publisher"]

    min_imps = st.slider(
        "Minimum impressions filter (campaigns & publishers)",
        min_value=0,
        max_value=int(max(campaigns["impressions"].max(), 1000)),
        value=0,
        step=250,
    )
    filtered_cmp = campaigns[campaigns["impressions"] >= min_imps]
    filtered_pub = publishers[publishers["impressions"] >= min_imps]

    c1, c2 = st.columns(2)
    with c1:
        if filtered_cmp.empty:
            st.info("No campaigns match the current minimum impression filter.")
        else:
            st.plotly_chart(
                bar_ctr_chart(filtered_cmp, "campaign_id", "CTR (%) by Campaign"),
                width="stretch",
            )
            st.dataframe(_format_ctr_table(filtered_cmp), width="stretch", hide_index=True)

    with c2:
        if filtered_pub.empty:
            st.info("No publishers match the current minimum impression filter.")
        else:
            st.plotly_chart(
                bar_ctr_chart(filtered_pub, "publisher_id", "CTR (%) by Publisher"),
                width="stretch",
            )
            st.dataframe(_format_ctr_table(filtered_pub), width="stretch", hide_index=True)

    st.subheader("Top Campaign x Publisher Pairs (min 100 impressions)")
    if not pairs.empty:
        st.plotly_chart(campaign_publisher_heatmap(pairs), width="stretch")
        st.dataframe(_format_ctr_table(pairs), width="stretch", hide_index=True)


def render_device_time(bundle: dict[str, Any]) -> None:
    st.header("Device and Time Analysis")
    by_device = bundle["tables"]["by_device"]
    by_hour = bundle["tables"]["by_hour"]
    by_date = bundle["tables"]["by_date"]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            bar_ctr_chart(by_device, "device_type", "CTR (%) by Device Type"),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            bar_volume_chart(by_device, "device_type", "Impressions by Device Type"),
            width="stretch",
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            line_trend_chart(
                by_hour, "event_hour", "ctr", "Hourly CTR (%) Profile", "CTR (%)", scale_pct=True
            ),
            width="stretch",
        )
    with c4:
        st.plotly_chart(
            line_trend_chart(by_hour, "event_hour", "impressions", "Hourly Impression Volume", "Impressions"),
            width="stretch",
        )

    st.subheader("Daily Performance Table")
    st.dataframe(_format_ctr_table(by_date), width="stretch", hide_index=True)


def render_ctr_prediction(
    processed_parquet: Path,
    models_dir: Path,
    metrics_payload: dict[str, Any] | None,
) -> None:
    st.header("CTR Prediction")
    if metrics_payload is None:
        st.error("No trained model artifacts found. Run `python -m scripts.train_models` first.")
        return

    options = cached_option_values(str(processed_parquet))
    model_keys = list(metrics_payload["models"].keys())
    best_key = metrics_payload["metadata"]["best_model"]
    default_idx = model_keys.index(best_key) if best_key in model_keys else 0

    selected_model = st.selectbox(
        "Model to score with (default = best validation Log Loss)",
        options=model_keys,
        index=default_idx,
        format_func=lambda k: metrics_payload["models"][k]["display_name"]
        + (" (Best)" if k == best_key else ""),
    )

    with st.form("ctr_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            campaign_id = st.selectbox("Campaign ID", options["campaign_id"])
            publisher_id = st.selectbox("Publisher ID", options["publisher_id"])
            device_type = st.selectbox("Device Type", options["device_type"])
            os_name = st.selectbox("Operating System", options["os"])
        with c2:
            browser = st.selectbox("Browser", options["browser"])
            country = st.selectbox("Country", options["country"])
            ad_format = st.selectbox("Ad Format", options["ad_format"])
            ad_slot_position = st.selectbox("Ad Slot Position", options["ad_slot_position"])
        with c3:
            session_depth = st.number_input(
                "Session Depth (ads already seen)", min_value=1.0, max_value=20.0, value=1.0, step=1.0
            )
            event_hour = st.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=20)
            day_date = st.date_input("Impression Date", value=datetime(2026, 12, 1).date())

        submitted = st.form_submit_button("Predict Click Probability", type="primary")

    if submitted:
        timestamp_str = f"{day_date.isoformat()} {event_hour:02d}:00:00"
        impression = {
            "timestamp": timestamp_str,
            "campaign_id": campaign_id,
            "publisher_id": publisher_id,
            "device_type": device_type,
            "os": os_name,
            "browser": browser,
            "country": country,
            "ad_format": ad_format,
            "ad_slot_position": ad_slot_position,
            "session_depth": float(session_depth),
        }
        result = predict_single_impression(
            impression=impression,
            models_dir=models_dir,
            model_name=selected_model,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Click Probability", f"{result['click_probability'] * 100:.2f}%")
        m2.metric("Decision Threshold (Val F1)", f"{result['threshold'] * 100:.2f}%")
        m3.metric("Binary Prediction", "Click (1)" if result["predicted_click"] == 1 else "No Click (0)")

        st.caption(
            f"Model used: `{result['model_name']}` | Training data source: `{result['data_source']}`"
        )
        with st.expander("Smoothed Historical CTR Features Used (from training split only)"):
            hist_df = pd.DataFrame(
                [{"Feature": k, "Value": v} for k, v in result["historical_context"].items()]
            )
            st.dataframe(hist_df, width="stretch", hide_index=True)


def render_model_evaluation(metrics_payload: dict[str, Any] | None) -> None:
    st.header("Model Evaluation")
    if metrics_payload is None:
        st.error("`models/metrics.json` not found. Run `python -m scripts.train_models` first.")
        return

    meta = metrics_payload["metadata"]
    best_key = meta["best_model"]
    baseline = metrics_payload["naive_baseline"]["test"]

    st.caption(
        f"Chronological split — Train: {meta['split_sizes']['train']:,} "
        f"(CTR {meta['split_ctr']['train']*100:.2f}%) | "
        f"Validation: {meta['split_sizes']['validation']:,} "
        f"(CTR {meta['split_ctr']['validation']*100:.2f}%) | "
        f"Test: {meta['split_sizes']['test']:,} "
        f"(CTR {meta['split_ctr']['test']*100:.2f}%) | "
        f"Selected by: `{meta['selection_criterion']}`"
    )

    rows = [
        {
            "Model": metrics_payload["naive_baseline"]["display_name"],
            "ROC-AUC": baseline["roc_auc"],
            "PR-AUC": baseline["pr_auc"],
            "Log Loss": baseline["log_loss"],
            "Brier": baseline.get("brier_score"),
            "Precision": baseline["precision"],
            "Recall": baseline["recall"],
            "F1": baseline["f1"],
            "Accuracy": baseline["accuracy"],
            "Mean Pred CTR (%)": round(baseline["mean_predicted_ctr"] * 100.0, 3),
            "Train Time (s)": 0.0,
        }
    ]
    for key, info in metrics_payload["models"].items():
        t = info["test"]
        rows.append(
            {
                "Model": info["display_name"] + (" (Best)" if key == best_key else ""),
                "ROC-AUC": t["roc_auc"],
                "PR-AUC": t["pr_auc"],
                "Log Loss": t["log_loss"],
                "Brier": t.get("brier_score"),
                "Precision": t["precision"],
                "Recall": t["recall"],
                "F1": t["f1"],
                "Accuracy": t["accuracy"],
                "Mean Pred CTR (%)": round(t["mean_predicted_ctr"] * 100.0, 3),
                "Train Time (s)": info["training_time_seconds"],
            }
        )

    st.subheader("Held-out Test Set Comparison")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.info(
        f"**Why accuracy alone is misleading:** A naive constant model predicting no clicks "
        f"achieves **{baseline['accuracy']*100:.2f}% accuracy** on this imbalanced dataset, "
        f"yet finds **{baseline['recall']*100:.1f}% of real clicks** (PR-AUC = {baseline['pr_auc']:.4f}). "
        f"For CTR prediction, **Log Loss** (probability calibration), **PR-AUC**, and **ROC-AUC** "
        f"are far more informative."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(roc_comparison_chart(metrics_payload), width="stretch")
    with c2:
        st.plotly_chart(pr_comparison_chart(metrics_payload), width="stretch")

    st.plotly_chart(calibration_comparison_chart(metrics_payload), width="stretch")
    st.caption(
        "In ad-tech bidding, well-calibrated probabilities matter because expected value scales "
        "linearly with predicted CTR (points closer to the dashed diagonal = better calibration)."
    )

    model_keys = list(metrics_payload["models"].keys())
    inspect_key = st.selectbox(
        "Inspect confusion matrix & feature importances",
        options=model_keys,
        index=model_keys.index(best_key) if best_key in model_keys else 0,
        format_func=lambda k: metrics_payload["models"][k]["display_name"],
    )
    selected_info = metrics_payload["models"][inspect_key]

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            confusion_matrix_chart(
                selected_info["test"]["confusion_matrix"],
                selected_info["display_name"],
            ),
            width="stretch",
        )
    with c4:
        st.plotly_chart(
            feature_importance_chart(
                selected_info["top_features"],
                selected_info["display_name"],
            ),
            width="stretch",
        )


def render_data_quality(bundle: dict[str, Any], processed_parquet: Path) -> None:
    st.header("Data Processing and Data Quality")
    quality = bundle["tables"]["data_quality"].iloc[0]
    total = int(quality["total_rows"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed Rows", f"{total:,}")
    c2.metric("Missing session_depth", f"{int(quality['missing_session_depth']):,}")
    c3.metric("Unknown browser", f"{int(quality['unknown_browser']):,}")
    c4.metric("Unknown country", f"{int(quality['unknown_country']):,}")

    balance_df = pd.DataFrame(
        [
            {"Label": "No Click (0)", "Count": int(quality["total_non_clicks"])},
            {"Label": "Click (1)", "Count": int(quality["total_clicks"])},
        ]
    )
    st.subheader("Target Class Balance")
    st.plotly_chart(
        bar_volume_chart(balance_df.rename(columns={"Count": "impressions", "Label": "click_label"}), "click_label", "Clicks vs Non-Clicks"),
        width="stretch",
    )

    st.subheader("Pipeline & Environment Notes")
    st.markdown(
        f"""
        - **Active analytics backend:** `{bundle['backend']}`
        - **Provenance label(s) in data:** `{bundle['data_source']}`
        - **Processed Parquet file:** `{processed_parquet}` ({processed_parquet.stat().st_size / (1024 * 1024):.2f} MB)
        - **PySpark processing mode:** `local[*]` (single-machine learning mode; does not prove distributed cluster scale over billions of records).
        - **Windows note:** Without Hadoop `winutils.exe`, Spark executes all cleaning and aggregations in the JVM and saves local Parquet via PyArrow.
        - **PostgreSQL loader:** Copy `.env.example` to `.env` with your PostgreSQL credentials and run `python -m scripts.load_postgres` to serve this dashboard directly from PostgreSQL.
        """
    )


def main() -> None:
    config = load_config()
    processed_dir = resolve_path(config["data"]["processed_dir"])
    processed_parquet = processed_dir / "processed_impressions.parquet"
    models_dir = resolve_path(config["models"]["artifacts_dir"])
    metrics_path = models_dir / "metrics.json"

    st.sidebar.title("AdPulse")
    st.sidebar.caption("Advertising Intelligence & CTR Prediction")
    section = st.sidebar.radio("Navigate", SECTIONS)

    st.title("AdPulse — Advertising Intelligence & CTR Platform")

    if not processed_parquet.exists():
        st.error(
            f"Processed dataset not found at `{processed_parquet}`. Run:\n\n"
            "```powershell\n"
            "python -m scripts.generate_data\n"
            "python -m scripts.run_processing\n"
            "```"
        )
        return

    bundle = cached_analytics(str(processed_dir))
    metrics_payload = cached_metrics(str(metrics_path))
    _render_provenance_banner(bundle)

    if section == "Overview":
        render_overview(bundle)
    elif section == "Advertising Analytics":
        render_advertising_analytics(bundle)
    elif section == "Campaign and Publisher Analysis":
        render_campaign_publisher(bundle)
    elif section == "Device and Time Analysis":
        render_device_time(bundle)
    elif section == "CTR Prediction":
        render_ctr_prediction(processed_parquet, models_dir, metrics_payload)
    elif section == "Model Evaluation":
        render_model_evaluation(metrics_payload)
    elif section == "Data Processing and Data Quality":
        render_data_quality(bundle, processed_parquet)


if __name__ == "__main__":
    main()
