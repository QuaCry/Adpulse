"""Reusable Plotly chart builders for the AdPulse Streamlit dashboard.

Every chart accepts real DataFrames or metric dictionaries produced by the
PySpark, SQL analytics, or ML training modules. No values are hardcoded.
"""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = ("#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#6366F1")


def bar_ctr_chart(
    df: pd.DataFrame,
    category_col: str,
    title: str,
    color_col: str | None = None,
) -> go.Figure:
    """Plot CTR (%) by category with exact click and impression hover tooltips."""
    plot_df = df.copy()
    plot_df["ctr_pct"] = plot_df["ctr"] * 100.0
    fig = px.bar(
        plot_df,
        x=category_col,
        y="ctr_pct",
        color=color_col,
        barmode="group" if color_col else "relative",
        title=title,
        labels={category_col: category_col.replace("_", " ").title(), "ctr_pct": "CTR (%)"},
        hover_data={"impressions": ":,", "clicks": ":,", "ctr_pct": ":.3f"},
        color_discrete_sequence=list(PALETTE),
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def bar_volume_chart(df: pd.DataFrame, category_col: str, title: str) -> go.Figure:
    """Plot impression volume by category."""
    hover_cols = {"impressions": ":,"}
    if "clicks" in df.columns:
        hover_cols["clicks"] = ":,"
    fig = px.bar(
        df,
        x=category_col,
        y="impressions",
        title=title,
        labels={category_col: category_col.replace("_", " ").title(), "impressions": "Count" if "clicks" not in df.columns else "Impressions"},
        hover_data=hover_cols,
        color_discrete_sequence=["#0EA5E9"],
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def line_trend_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    y_label: str,
    scale_pct: bool = False,
) -> go.Figure:
    """Plot a time-series or hourly trend line chart."""
    plot_df = df.copy()
    if scale_pct:
        plot_df[y_col] = plot_df[y_col] * 100.0
    fig = px.line(
        plot_df,
        x=x_col,
        y=y_col,
        markers=True,
        title=title,
        labels={x_col: x_col.replace("_", " ").title(), y_col: y_label},
        color_discrete_sequence=["#2563EB"],
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def campaign_publisher_heatmap(df: pd.DataFrame) -> go.Figure:
    """Plot a heatmap of top campaign x publisher CTR (%)."""
    plot_df = df.copy()
    plot_df["ctr_pct"] = plot_df["ctr"] * 100.0
    pivot = plot_df.pivot_table(
        index="campaign_id",
        columns="publisher_id",
        values="ctr_pct",
        aggfunc="mean",
    )
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Blues",
        title="Top Campaign x Publisher CTR (%) Heatmap",
        labels={"color": "CTR (%)"},
    )
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def roc_comparison_chart(metrics_payload: dict[str, Any]) -> go.Figure:
    """Overlay ROC curves for all evaluated models against random chance."""
    fig = go.Figure()
    for idx, model_info in enumerate(metrics_payload.get("models", {}).values()):
        roc = model_info["test"]["roc_curve"]
        auc = model_info["test"]["roc_auc"]
        fig.add_trace(
            go.Scatter(
                x=roc["x"],
                y=roc["y"],
                mode="lines",
                name=f"{model_info['display_name']} (AUC={auc:.4f})",
                line=dict(color=PALETTE[idx % len(PALETTE)], width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Chance (AUC=0.5000)",
            line=dict(color="#94A3B8", dash="dash"),
        )
    )
    fig.update_layout(
        title="ROC Curve Comparison (Held-out Test Set)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def pr_comparison_chart(metrics_payload: dict[str, Any]) -> go.Figure:
    """Overlay Precision-Recall curves with the base CTR positive rate line."""
    fig = go.Figure()
    base_ctr = metrics_payload.get("metadata", {}).get("split_ctr", {}).get("test", 0.0)
    for idx, model_info in enumerate(metrics_payload.get("models", {}).values()):
        pr = model_info["test"]["pr_curve"]
        ap = model_info["test"]["pr_auc"]
        fig.add_trace(
            go.Scatter(
                x=pr["x"],
                y=pr["y"],
                mode="lines",
                name=f"{model_info['display_name']} (PR-AUC={ap:.4f})",
                line=dict(color=PALETTE[idx % len(PALETTE)], width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[base_ctr, base_ctr],
            mode="lines",
            name=f"Base Click Rate ({base_ctr * 100:.2f}%)",
            line=dict(color="#94A3B8", dash="dash"),
        )
    )
    fig.update_layout(
        title="Precision-Recall Curve Comparison (Held-out Test Set)",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=400,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def calibration_comparison_chart(metrics_payload: dict[str, Any]) -> go.Figure:
    """Plot a reliability diagram comparing predicted CTR vs observed click rate."""
    fig = go.Figure()
    max_val = 0.05
    for idx, model_info in enumerate(metrics_payload.get("models", {}).values()):
        cal = model_info["test"].get("calibration_curve")
        if not cal:
            continue
        x_vals = cal["mean_predicted"]
        y_vals = cal["fraction_positive"]
        max_val = max(max_val, max(x_vals), max(y_vals))
        brier = model_info["test"].get("brier_score")
        suffix = f" (Brier={brier:.4f})" if brier is not None else ""
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=f"{model_info['display_name']}{suffix}",
                line=dict(color=PALETTE[idx % len(PALETTE)], width=2.5),
            )
        )
    upper = min(1.0, max_val * 1.1)
    fig.add_trace(
        go.Scatter(
            x=[0, upper],
            y=[0, upper],
            mode="lines",
            name="Perfect Calibration",
            line=dict(color="#94A3B8", dash="dash"),
        )
    )
    fig.update_layout(
        title="Calibration Reliability Diagram (Predicted vs Observed CTR)",
        xaxis_title="Mean Predicted Click Probability (Quantile Bin)",
        yaxis_title="Observed Click Rate",
        height=380,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def confusion_matrix_chart(cm: dict[str, int], model_name: str) -> go.Figure:
    """Render a 2x2 confusion matrix heatmap from real counts."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = px.imshow(
        z,
        x=["Predicted: No Click", "Predicted: Click"],
        y=["Actual: No Click", "Actual: Click"],
        text_auto=",d",
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {model_name} (Validation-Tuned Threshold)",
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=30))
    return fig


def feature_importance_chart(top_features: list[dict[str, Any]], model_name: str) -> go.Figure:
    """Plot horizontal bar chart of top features for the chosen model."""
    df = pd.DataFrame(top_features).iloc[::-1]
    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top Features — {model_name}",
        labels={"importance": "Importance / |Coefficient|", "feature": "Feature"},
        color_discrete_sequence=["#6366F1"],
    )
    fig.update_layout(height=480, margin=dict(l=20, r=20, t=50, b=30))
    return fig
