"""Altair charts for shallow decision tree and regularized linear feature drivers."""

from __future__ import annotations

import altair as alt
import pandas as pd

from textray.visuals.theme import (
    NEG_COLOR,
    POS_COLOR,
    apply_theme,
    class_color_scale,
)


def build_decision_tree_chart(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    tree_cv_auc: float,
    representation: str,
) -> alt.TopLevelMixin | None:
    """Build a crisp, custom Altair node-link decision tree visualization."""
    if nodes_df.empty:
        return None

    x_min = float(nodes_df["x"].min()) - 0.75
    x_max = float(nodes_df["x"].max()) + 0.75
    y_min = float(nodes_df["y"].min()) - 0.55
    y_max = float(nodes_df["y"].max()) + 0.55

    n_leaves = max(1, int(nodes_df["is_leaf"].sum()))
    max_depth = max(1, int(nodes_df["depth"].max()))
    card_w = 114
    card_h = 40
    width = max(580, min(920, n_leaves * 124))
    height = max(300, (max_depth + 1) * 115)

    x_scale = alt.Scale(domain=[x_min, x_max])
    y_scale = alt.Scale(domain=[y_min, y_max])

    plot_nodes = nodes_df.copy()

    def _fit(text: str, max_chars: int = 16) -> str:
        s = str(text)
        return s if len(s) <= max_chars else s[: max_chars - 1].rstrip() + "…"

    plot_nodes["card_line1"] = plot_nodes["label_line1"].apply(lambda s: _fit(s, 17))
    plot_nodes["card_line2"] = plot_nodes["label_line2"].apply(lambda s: _fit(s, 19))

    layers: list[alt.Chart] = []

    if not edges_df.empty:
        plot_edges = edges_df.copy()

        def _short_branch(raw: str) -> str:
            s = str(raw)
            if s.startswith("NOT "):
                return "absent"
            if s.startswith("HAS "):
                return "present"
            if " ≤ " in s:
                return "≤ " + s.split(" ≤ ", 1)[1]
            if " > " in s:
                return "> " + s.split(" > ", 1)[1]
            return _fit(s, 12)

        plot_edges["short_branch"] = plot_edges["branch_label"].apply(_short_branch)
        lines = (
            alt.Chart(plot_edges)
            .mark_rule(color="#94A3B8", strokeWidth=1.8)
            .encode(
                x=alt.X("x:Q", scale=x_scale, axis=None),
                y=alt.Y("y:Q", scale=y_scale, axis=None),
                x2="x2:Q",
                y2="y2:Q",
            )
        )
        edge_bg = (
            alt.Chart(plot_edges)
            .mark_rect(width=46, height=15, cornerRadius=3, fill="#FFFFFF", opacity=0.92)
            .encode(
                x=alt.X("mid_x:Q", scale=x_scale, axis=None),
                y=alt.Y("mid_y:Q", scale=y_scale, axis=None),
            )
        )
        edge_labels = (
            alt.Chart(plot_edges)
            .mark_text(fontSize=9.5, fontWeight=600, color="#334155")
            .encode(
                x=alt.X("mid_x:Q", scale=x_scale, axis=None),
                y=alt.Y("mid_y:Q", scale=y_scale, axis=None),
                text="short_branch:N",
                tooltip=[alt.Tooltip("branch_label:N", title="Split Condition")],
            )
        )
        layers.extend([lines, edge_bg, edge_labels])

    # Wide rounded node cards colored smoothly by % positive class so labels stay inside
    node_cards = (
        alt.Chart(plot_nodes)
        .mark_rect(
            width=card_w,
            height=card_h,
            cornerRadius=7,
            stroke="#1E293B",
            strokeWidth=1.2,
        )
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            fill=alt.Fill(
                "pos_pct:Q",
                title=f"% {pos_name}",
                scale=alt.Scale(
                    domain=[0.0, 50.0, 100.0],
                    range=[NEG_COLOR, "#E2E8F0", POS_COLOR],
                ),
            ),
            tooltip=[
                alt.Tooltip("label_line1:N", title="Node"),
                alt.Tooltip("n_samples:Q", title="Samples", format=","),
                alt.Tooltip("pos_count:Q", title=f"{pos_name} Count", format=","),
                alt.Tooltip("neg_count:Q", title=f"{neg_name} Count", format=","),
                alt.Tooltip("pos_pct:Q", title=f"% {pos_name}", format=".1f"),
                alt.Tooltip("rule_path:N", title="Decision Path"),
                alt.Tooltip("example_snippet:N", title="Representative Doc"),
            ],
        )
    )

    line1_text = (
        alt.Chart(plot_nodes)
        .mark_text(dy=-7, fontSize=10.5, fontWeight=700)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            text="card_line1:N",
            color=alt.condition(
                "(datum.pos_pct >= 72) || (datum.pos_pct <= 28)",
                alt.value("#FFFFFF"),
                alt.value("#0F172A"),
            ),
        )
    )

    line2_text = (
        alt.Chart(plot_nodes)
        .mark_text(dy=8, fontSize=9.5, fontWeight=500)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            text="card_line2:N",
            color=alt.condition(
                "(datum.pos_pct >= 72) || (datum.pos_pct <= 28)",
                alt.value("#F8FAFC"),
                alt.value("#334155"),
            ),
        )
    )

    layers.extend([node_cards, line1_text, line2_text])
    chart = alt.layer(*layers).properties(
        width=width,
        height=height,
        title=alt.Title(
            f"Shallow Decision Tree Surrogate ({representation.upper()})",
            subtitle=f"5-Fold CV ROC-AUC = {tree_cv_auc:.3f} • Hover any node to inspect path & sample text",
        ),
    )
    return apply_theme(chart)


def build_linear_drivers_chart(
    plot_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    cv_auc: float,
    penalty: str,
) -> alt.TopLevelMixin | None:
    """Build diverging bar chart for sparse linear model coefficients."""
    if plot_df.empty:
        return None

    color_scale = class_color_scale(pos_name, neg_name)
    height = max(240, min(680, len(plot_df) * 16 + 40))

    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y(
                "term:N", sort=alt.EncodingSortField(field="weight", order="descending"), title=None
            ),
            x=alt.X("weight:Q", title=f"Logistic Regression Weight ({penalty.upper()})"),
            color=alt.Color("dominant_class:N", scale=color_scale, title="Pushes Toward"),
            tooltip=[
                alt.Tooltip("term:N", title="Term"),
                alt.Tooltip("dominant_class:N", title="Class"),
                alt.Tooltip("weight:Q", title="Weight", format="+.4f"),
                alt.Tooltip("pos_doc_pct:Q", title=f"% {pos_name} Docs", format=".1f"),
                alt.Tooltip("neg_doc_pct:Q", title=f"% {neg_name} Docs", format=".1f"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#334155").encode(x="x:Q")
    chart = (bars + zero).properties(
        width=560,
        height=height,
        title=alt.Title(
            f"Top Linear Classification Drivers ({penalty.upper()} Regularization)",
            subtitle=f"5-Fold Stratified CV ROC-AUC = {cv_auc:.3f}",
        ),
    )
    return apply_theme(chart)
