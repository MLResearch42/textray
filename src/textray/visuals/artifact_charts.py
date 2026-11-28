"""Altair charts for surface metadata canary, pattern/boundary audit, ablation, and duplicates."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from textray.visuals.theme import (
    ACCENT_COLOR,
    AMBER_COLOR,
    NEUTRAL_COLOR,
    POS_COLOR,
    WARNING_COLOR,
    apply_theme,
    class_color_scale,
)


def build_surface_audit_chart(
    summary_df: pd.DataFrame,
    doc_feat_df: pd.DataFrame,
    top_features: list[str],
    pos_name: str,
    neg_name: str,
    canary_auc: float,
) -> alt.TopLevelMixin:
    """Build effect-size bar chart + density plots for top structural features."""
    color_scale = class_color_scale(pos_name, neg_name)

    eff_df = summary_df.copy()
    eff_df["direction"] = np.where(eff_df["cohens_d"] >= 0, pos_name, neg_name)
    order = eff_df["feature"].tolist()

    bars = (
        alt.Chart(eff_df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("feature:N", sort=order, title="Surface Feature"),
            x=alt.X(
                "cohens_d:Q", title=f"Standardized Difference (Cohen's d: {pos_name} − {neg_name})"
            ),
            color=alt.Color("direction:N", scale=color_scale, title="Higher In"),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("cohens_d:Q", title="Cohen's d", format="+.3f"),
                alt.Tooltip("pos_mean:Q", title=f"{pos_name} Mean", format=".3f"),
                alt.Tooltip("neg_mean:Q", title=f"{neg_name} Mean", format=".3f"),
                alt.Tooltip("canary_weight:Q", title="Canary Weight", format="+.3f"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#334155").encode(x="x:Q")
    top_panel = (bars + zero).properties(
        width=580,
        height=260,
        title=alt.Title(
            "Non-Semantic Feature Shifts",
            subtitle=f"Metadata-Only Canary 5-Fold CV ROC-AUC = {canary_auc:.3f}",
        ),
    )

    if not top_features or doc_feat_df.empty:
        return apply_theme(top_panel)

    # Boxplot / trimmed distribution panels for top 4 structural features
    melted = doc_feat_df.melt(
        id_vars=["class_label"],
        value_vars=top_features,
        var_name="feature",
        value_name="value",
    )
    # Clip extreme 99th percentile per feature for readable boxplots
    clipped_parts = []
    for _feat, grp in melted.groupby("feature", sort=False):
        hi = float(np.quantile(grp["value"], 0.99))
        g = grp.copy()
        g["value"] = g["value"].clip(upper=hi)
        clipped_parts.append(g)
    plot_melt = pd.concat(clipped_parts, ignore_index=True)

    dist_chart = (
        alt.Chart(plot_melt)
        .mark_boxplot(extent="min-max", size=24, outliers=False)
        .encode(
            x=alt.X("value:Q", title=None, scale=alt.Scale(zero=False)),
            y=alt.Y("class_label:N", title=None, sort=[pos_name, neg_name]),
            color=alt.Color("class_label:N", scale=color_scale, legend=None),
        )
        .properties(width=270, height=75)
        .facet(
            facet=alt.Facet("feature:N", sort=top_features, title=None),
            columns=2,
            title="Distributions of Top 4 Structural Features (99th-Pct Clipped)",
        )
        .resolve_scale(x="independent")
    )

    return apply_theme(alt.vconcat(top_panel, dist_chart, spacing=24))


def build_pattern_audit_chart(
    pattern_df: pd.DataFrame,
    header_df: pd.DataFrame,
    footer_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    boundary_tokens: int,
) -> alt.TopLevelMixin:
    """Build grouped regex pattern hit-rate chart + header/footer diverging bars."""
    color_scale = class_color_scale(pos_name, neg_name)
    order = pattern_df["pattern"].tolist()

    melted = pattern_df.melt(
        id_vars=["pattern", "pct_gap", "total_matches"],
        value_vars=["pos_pct", "neg_pct"],
        var_name="cls_key",
        value_name="doc_pct",
    )
    melted["class_label"] = melted["cls_key"].map({"pos_pct": pos_name, "neg_pct": neg_name})

    pat_chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            y=alt.Y("pattern:N", sort=order, title="Artifact Pattern"),
            yOffset=alt.YOffset("class_label:N", sort=[pos_name, neg_name]),
            x=alt.X("doc_pct:Q", title="Documents Containing Pattern (%)"),
            color=alt.Color("class_label:N", scale=color_scale, title="Class"),
            tooltip=[
                alt.Tooltip("pattern:N", title="Pattern"),
                alt.Tooltip("class_label:N", title="Class"),
                alt.Tooltip("doc_pct:Q", title="% of Class Docs", format=".1f"),
                alt.Tooltip("pct_gap:Q", title="Pos − Neg Gap (pp)", format="+.1f"),
                alt.Tooltip("total_matches:Q", title="Total Docs", format=","),
            ],
        )
        .properties(width=580, height=300, title="Artifact Pattern Prevalence by Class")
    )

    def _boundary_panel(df_b: pd.DataFrame, title: str) -> alt.LayerChart | None:
        if df_b.empty:
            return None
        top_p = df_b[df_b["score"] > 0].head(6)
        top_n = df_b[df_b["score"] < 0].tail(6)
        sub = pd.concat([top_p, top_n], ignore_index=True)
        if sub.empty:
            return None
        bars = (
            alt.Chart(sub)
            .mark_bar(cornerRadiusEnd=2)
            .encode(
                y=alt.Y(
                    "term:N",
                    sort=alt.EncodingSortField(field="score", order="descending"),
                    title=None,
                ),
                x=alt.X("score:Q", title="Log-Odds Z"),
                color=alt.Color("dominant_class:N", scale=color_scale, legend=None),
                tooltip=[
                    alt.Tooltip("term:N", title="Term"),
                    alt.Tooltip("dominant_class:N", title="Class"),
                    alt.Tooltip("score:Q", title="Log-Odds Z", format=".2f"),
                    alt.Tooltip("pos_doc_pct:Q", title=f"% {pos_name}", format=".1f"),
                    alt.Tooltip("neg_doc_pct:Q", title=f"% {neg_name}", format=".1f"),
                ],
            )
        )
        zr = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#334155").encode(x="x:Q")
        return (bars + zr).properties(width=270, height=220, title=title)

    h_panel = _boundary_panel(header_df, f"Header Tokens (First {boundary_tokens})")
    f_panel = _boundary_panel(footer_df, f"Footer Tokens (Last {boundary_tokens})")
    boundary_panels: list[alt.LayerChart] = [p for p in [h_panel, f_panel] if p is not None]

    if boundary_panels:
        bottom: alt.LayerChart | alt.HConcatChart = (
            boundary_panels[0]
            if len(boundary_panels) == 1
            else alt.hconcat(*boundary_panels, spacing=24)
        )
        return apply_theme(alt.vconcat(pat_chart, bottom, spacing=24))

    return apply_theme(pat_chart)


def build_shortcut_ablation_chart(
    ablation_df: pd.DataFrame,
    base_auc: float,
) -> alt.TopLevelMixin:
    """Build horizontal bar chart comparing baseline AUC vs masked-feature ablations."""
    order = ablation_df["scenario"].tolist()
    color_scale = alt.Scale(
        domain=["baseline", "ablation", "canary"],
        range=[POS_COLOR, ACCENT_COLOR, AMBER_COLOR],
    )

    bars = (
        alt.Chart(ablation_df)
        .mark_bar(cornerRadiusEnd=3, size=24)
        .encode(
            y=alt.Y("scenario:N", sort=order, title=None),
            x=alt.X(
                "roc_auc:Q",
                title="5-Fold Stratified CV ROC-AUC",
                scale=alt.Scale(domain=[0.4, 1.02]),
            ),
            color=alt.Color("kind:N", scale=color_scale, title="Audit Type"),
            tooltip=[
                alt.Tooltip("scenario:N", title="Scenario"),
                alt.Tooltip("roc_auc:Q", title="CV ROC-AUC", format=".4f"),
                alt.Tooltip("delta_auc:Q", title="Δ AUC vs Baseline", format="+.4f"),
            ],
        )
    )
    labels = (
        alt.Chart(ablation_df)
        .mark_text(align="left", dx=6, fontSize=11, fontWeight=600, color="#0F172A")
        .encode(
            y=alt.Y("scenario:N", sort=order),
            x=alt.X("roc_auc:Q"),
            text=alt.Text("roc_auc:Q", format=".3f"),
        )
    )
    ref_base = (
        alt.Chart(pd.DataFrame({"x": [base_auc]}))
        .mark_rule(color=POS_COLOR, strokeDash=[4, 4], strokeWidth=1.5)
        .encode(x="x:Q")
    )
    ref_rand = (
        alt.Chart(pd.DataFrame({"x": [0.5]}))
        .mark_rule(color=NEUTRAL_COLOR, strokeDash=[2, 2], strokeWidth=1.2)
        .encode(x="x:Q")
    )

    chart = (bars + labels + ref_base + ref_rand).properties(
        width=540,
        height=max(200, len(ablation_df) * 38),
        title="Shortcut Sensitivity & Feature-Masking Ablation",
    )
    return apply_theme(chart)


def build_duplicates_chart(summary_df: pd.DataFrame) -> alt.TopLevelMixin:
    """Build duplicate, label-conflict, and split-leakage count bar chart."""
    order = summary_df["category"].tolist()
    df_plot = summary_df.copy()
    df_plot["bar_color"] = df_plot["category"].apply(
        lambda c: (
            WARNING_COLOR
            if ("Conflict" in c or "Leakage" in c)
            else (AMBER_COLOR if "Near" in c else POS_COLOR)
        )
    )

    bars = (
        alt.Chart(df_plot)
        .mark_bar(cornerRadiusEnd=3, size=28)
        .encode(
            y=alt.Y("category:N", sort=order, title=None),
            x=alt.X("count:Q", title="Number of Document Pairs"),
            color=alt.Color("bar_color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("count:Q", title="Pairs", format=","),
            ],
        )
    )
    labels = bars.mark_text(
        align="left", dx=6, fontSize=11, fontWeight=600, color="#0F172A"
    ).encode(
        text=alt.Text("count:Q", format=","),
        color=alt.value("#0F172A"),
    )
    chart = (bars + labels).properties(
        width=520,
        height=max(160, len(summary_df) * 44),
        title="Duplicate & Leakage Pair Summary",
    )
    return apply_theme(chart)
