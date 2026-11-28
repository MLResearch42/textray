"""Altair charts for error-slice analysis, label noise suspects, and baseline benchmarks."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from textray.visuals.theme import (
    ACCENT_COLOR,
    AMBER_COLOR,
    NEG_COLOR,
    NEUTRAL_COLOR,
    POS_COLOR,
    WARNING_COLOR,
    apply_theme,
    class_color_scale,
)


def build_error_analysis_chart(
    confusion_df: pd.DataFrame,
    proba_df: pd.DataFrame,
    fp_terms_df: pd.DataFrame,
    fn_terms_df: pd.DataFrame,
) -> alt.TopLevelMixin:
    """Build multi-panel error breakdown: outcome counts, confidence histogram, and FP/FN drivers."""
    outcome_scale = alt.Scale(
        domain=["TP", "TN", "FP", "FN"],
        range=[POS_COLOR, ACCENT_COLOR, WARNING_COLOR, AMBER_COLOR],
    )

    conf_bars = (
        alt.Chart(confusion_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=48)
        .encode(
            x=alt.X("outcome:N", sort=["TP", "TN", "FP", "FN"], title="Outcome"),
            y=alt.Y("count:Q", title="Documents"),
            color=alt.Color("outcome:N", scale=outcome_scale, legend=None),
            tooltip=[
                alt.Tooltip("outcome:N", title="Outcome"),
                alt.Tooltip("description:N", title="Meaning"),
                alt.Tooltip("count:Q", title="Documents", format=","),
            ],
        )
    )
    conf_lbl = conf_bars.mark_text(dy=-8, fontSize=11, fontWeight=600, color="#0F172A").encode(
        text=alt.Text("count:Q", format=","),
        color=alt.value("#0F172A"),
    )
    left_top = (conf_bars + conf_lbl).properties(width=240, height=220, title="Prediction Outcomes")

    top_row: alt.LayerChart | alt.HConcatChart
    if not proba_df.empty:
        hist = (
            alt.Chart(proba_df)
            .mark_bar(opacity=0.82)
            .encode(
                x=alt.X(
                    "y_proba:Q",
                    bin=alt.Bin(maxbins=20, extent=[0, 1]),
                    title="Predicted Positive Probability",
                ),
                y=alt.Y("count():Q", title="Documents"),
                color=alt.Color("outcome:N", scale=outcome_scale, title="Outcome"),
                tooltip=[
                    alt.Tooltip("outcome:N", title="Outcome"),
                    alt.Tooltip("count():Q", title="Docs", format=","),
                ],
            )
            .properties(width=340, height=220, title="Confidence Distribution by Outcome")
        )
        top_row = alt.hconcat(left_top, hist, spacing=24)
    else:
        top_row = left_top

    driver_panels: list[alt.Chart] = []
    for df_err, title, color in [
        (fp_terms_df, "False Positive Drivers (FP vs TN)", WARNING_COLOR),
        (fn_terms_df, "False Negative Drivers (FN vs TP)", AMBER_COLOR),
    ]:
        if df_err.empty:
            continue
        h = max(200, min(420, len(df_err) * 18 + 30))
        panel = (
            alt.Chart(df_err)
            .mark_bar(color=color, cornerRadiusEnd=3)
            .encode(
                y=alt.Y(
                    "term:N",
                    sort=alt.EncodingSortField(field="score", order="descending"),
                    title=None,
                ),
                x=alt.X("score:Q", title="Log-Odds Z-Score"),
                tooltip=[
                    alt.Tooltip("term:N", title="Term"),
                    alt.Tooltip("score:Q", title="Log-Odds Z", format=".2f"),
                    alt.Tooltip("pos_doc_pct:Q", title="% Error Docs", format=".1f"),
                    alt.Tooltip("neg_doc_pct:Q", title="% Correct Docs", format=".1f"),
                    alt.Tooltip("example_snippet:N", title="Sample Text"),
                ],
            )
            .properties(width=285, height=h, title=title)
        )
        driver_panels.append(panel)

    if driver_panels:
        bottom: alt.Chart | alt.HConcatChart = (
            driver_panels[0] if len(driver_panels) == 1 else alt.hconcat(*driver_panels, spacing=24)
        )
        return apply_theme(alt.vconcat(top_row, bottom, spacing=24))

    return apply_theme(top_row)


def build_label_issues_chart(
    issues_df: pd.DataFrame,
    top_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    source_label: str,
) -> alt.TopLevelMixin | None:
    """Build disagreement histogram + top suspected mislabeled documents chart."""
    if issues_df.empty:
        return None

    color_scale = class_color_scale(pos_name, neg_name)

    # Bin in pandas so the chart carries 25 rows, not one row (and snippet) per document.
    n_bins = 25
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(issues_df["disagreement_score"].clip(0.0, 1.0), bins=edges)
    bins_df = pd.DataFrame(
        {"bin_start": edges[:-1].round(4), "bin_end": edges[1:].round(4), "documents": counts}
    )
    hist = (
        alt.Chart(bins_df)
        # No cornerRadius here: Vega-Lite drops the x range of pre-binned bars that have one.
        .mark_bar(color=NEUTRAL_COLOR, opacity=0.85, binSpacing=1)
        .encode(
            x=alt.X(
                "bin_start:Q",
                bin="binned",
                scale=alt.Scale(domain=[0, 1]),
                title="Label Disagreement Score (1.0 = Highest-Confidence Conflict)",
            ),
            x2="bin_end:Q",
            y=alt.Y("documents:Q", title="Documents"),
            color=alt.condition(
                "datum.bin_start >= 0.75",
                alt.value(WARNING_COLOR),
                alt.value(NEUTRAL_COLOR),
            ),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="From", format=".2f"),
                alt.Tooltip("bin_end:Q", title="To", format=".2f"),
                alt.Tooltip("documents:Q", title="Documents", format=","),
            ],
        )
    )
    thresh_rule = (
        alt.Chart(pd.DataFrame({"x": [0.75]}))
        .mark_rule(color=WARNING_COLOR, strokeDash=[4, 4], strokeWidth=1.5)
        .encode(x="x:Q")
    )
    top_panel = (hist + thresh_rule).properties(
        width=580,
        height=190,
        title=alt.Title("Label Disagreement Distribution", subtitle=f"Scored using {source_label}"),
    )

    if top_df.empty:
        return apply_theme(top_panel)

    suspect_plot = top_df.head(15).copy()
    suspect_plot["doc_label"] = suspect_plot["doc_index"].apply(lambda i: f"Doc #{i}")
    bars = (
        alt.Chart(suspect_plot)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("doc_label:N", sort=suspect_plot["doc_label"].tolist(), title="Top Suspects"),
            x=alt.X(
                "disagreement_score:Q", title="Disagreement Score", scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color("given_label:N", scale=color_scale, title="Given Label"),
            tooltip=[
                alt.Tooltip("doc_index:Q", title="Doc Index", format=","),
                alt.Tooltip("given_label:N", title="Given Label"),
                alt.Tooltip("suggested_label:N", title="Suggested Label"),
                alt.Tooltip("pos_proba:Q", title=f"P({pos_name})", format=".3f"),
                alt.Tooltip("disagreement_score:Q", title="Disagreement", format=".3f"),
                alt.Tooltip("snippet:N", title="Text Snippet"),
            ],
        )
        .properties(
            width=580,
            height=max(200, len(suspect_plot) * 20),
            title="Top 15 Suspected Label Issues",
        )
    )
    return apply_theme(alt.vconcat(top_panel, bars, spacing=24))


def build_model_vs_baseline_chart(bench_df: pd.DataFrame) -> alt.TopLevelMixin:
    """Build grouped horizontal benchmark chart comparing user model vs simple baselines."""
    metrics_cols = [c for c in ["roc_auc", "f1", "accuracy"] if bench_df[c].notna().any()]
    melted = bench_df.melt(
        id_vars=["model", "kind"],
        value_vars=metrics_cols,
        var_name="metric",
        value_name="score",
    ).dropna(subset=["score"])

    metric_labels = {"roc_auc": "ROC-AUC", "f1": "F1 Score", "accuracy": "Accuracy"}
    melted["metric_label"] = melted["metric"].map(metric_labels)
    order = bench_df["model"].tolist()

    color_scale = alt.Scale(
        domain=["ROC-AUC", "F1 Score", "Accuracy"],
        range=[POS_COLOR, ACCENT_COLOR, NEG_COLOR],
    )

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("model:N", sort=order, title=None),
            yOffset=alt.YOffset("metric_label:N"),
            x=alt.X("score:Q", title="Score", scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("metric_label:N", scale=color_scale, title="Metric"),
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("score:Q", title="Score", format=".4f"),
            ],
        )
        .properties(
            width=540,
            height=max(200, len(bench_df) * 56),
            title="Model vs. Interpretable Baselines",
        )
    )
    return apply_theme(chart)
