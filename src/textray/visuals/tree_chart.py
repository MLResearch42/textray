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

# Approximate glyph widths (px per character) for the card fonts below; generous so text
# stays inside the card for typical sans-serif fonts.
_LINE1_CHAR_PX = 6.6  # 10.5px bold
_LINE2_CHAR_PX = 5.8  # 9.5px regular
_CARD_PADDING_PX = 16
_MIN_CARD_PX = 96
_MAX_CARD_PX = 230
_CARD_HEIGHT_PX = 40
_CARD_GAP_PX = 12  # minimum horizontal gap between two cards on the same row
_EDGE_MARGIN_PX = 10  # space between the outermost cards and the chart edge
_MAX_CLASS_NAME_ON_CARD = 12  # longer positive-class names are left off the cards
# Beyond these lengths a label is shortened with "…" (the tooltip keeps the full text).
_MAX_LINE1_CHARS = int((_MAX_CARD_PX - _CARD_PADDING_PX) / _LINE1_CHAR_PX)
_MAX_LINE2_CHARS = int((_MAX_CARD_PX - _CARD_PADDING_PX) / _LINE2_CHAR_PX)


def _fit(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def tree_card_width(line1: str, line2: str) -> float:
    """Width in px of a card that fits both of its label lines."""
    text_px = max(len(line1) * _LINE1_CHAR_PX, len(line2) * _LINE2_CHAR_PX)
    return float(min(_MAX_CARD_PX, max(_MIN_CARD_PX, text_px + _CARD_PADDING_PX)))


def tree_layout_unit_px(nodes: pd.DataFrame) -> float:
    """Pixels per x-unit so no two cards on the same row overlap.

    Each card has its own width (``card_w``). Neighbours on a row are at least one x-unit
    apart (leaves sit on consecutive integers; parents sit midway over their leaves), so
    the tightest neighbouring pair sets the scale.
    """
    unit = 0.0
    for _, row in nodes.sort_values("x").groupby("depth"):
        xs = row["x"].to_numpy(dtype=float)
        ws = row["card_w"].to_numpy(dtype=float)
        for i in range(1, len(xs)):
            dx = xs[i] - xs[i - 1]
            if dx > 0:
                unit = max(unit, (ws[i - 1] / 2 + ws[i] / 2 + _CARD_GAP_PX) / dx)
    return unit if unit > 0 else float(nodes["card_w"].max() + _CARD_GAP_PX)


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

    plot_nodes = nodes_df.copy()
    # Split nodes show the term itself (the edges below say how it splits); leaves show
    # the predicted class. Counts stay exact: each card is as wide as its own text.
    plot_nodes["card_line1"] = [
        _fit(f"'{term}'" if not leaf else str(line1), _MAX_LINE1_CHARS)
        for term, leaf, line1 in zip(
            plot_nodes["split_term"], plot_nodes["is_leaf"], plot_nodes["label_line1"], strict=True
        )
    ]
    # Long class names would make every card wide, so the card then shows only the
    # percentage and the subtitle says which class it refers to.
    short_pct = len(pos_name) > _MAX_CLASS_NAME_ON_CARD
    if short_pct:
        plot_nodes["card_line2"] = [
            f"n={int(n):,} ({pos / max(int(n), 1) * 100:.0f}%)"
            for n, pos in zip(plot_nodes["n_samples"], plot_nodes["pos_count"], strict=True)
        ]
    else:
        plot_nodes["card_line2"] = [
            _fit(str(t), _MAX_LINE2_CHARS) for t in plot_nodes["label_line2"]
        ]
    plot_nodes["card_w"] = [
        tree_card_width(a, b)
        for a, b in zip(plot_nodes["card_line1"], plot_nodes["card_line2"], strict=True)
    ]

    # Horizontal scale: the tightest pair of neighbouring cards decides it. No upper cap:
    # a big tree scrolls sideways (report and notebook outputs allow it) rather than
    # overlapping its cards.
    unit_px = tree_layout_unit_px(plot_nodes)
    half_units = (plot_nodes["card_w"] / 2 + _EDGE_MARGIN_PX) / unit_px
    x_min = float((plot_nodes["x"] - half_units).min())
    x_max = float((plot_nodes["x"] + half_units).max())
    width = max(580, int(round((x_max - x_min) * unit_px)))
    if width > (x_max - x_min) * unit_px:  # narrow tree: centre it in the minimum width
        extra = (width / unit_px - (x_max - x_min)) / 2
        x_min, x_max = x_min - extra, x_max + extra
    px_per_x = width / (x_max - x_min)

    max_depth = max(1, int(nodes_df["depth"].max()))
    y_min = float(nodes_df["y"].min()) - 0.55
    y_max = float(nodes_df["y"].max()) + 0.55
    height = max(300, (max_depth + 1) * 115)
    px_per_y = height / (y_max - y_min)

    # Card corners in data units, so every card can have its own width.
    plot_nodes["card_x0"] = plot_nodes["x"] - plot_nodes["card_w"] / 2 / px_per_x
    plot_nodes["card_x1"] = plot_nodes["x"] + plot_nodes["card_w"] / 2 / px_per_x
    plot_nodes["card_y0"] = plot_nodes["y"] - _CARD_HEIGHT_PX / 2 / px_per_y
    plot_nodes["card_y1"] = plot_nodes["y"] + _CARD_HEIGHT_PX / 2 / px_per_y

    x_scale = alt.Scale(domain=[x_min, x_max])
    y_scale = alt.Scale(domain=[y_min, y_max])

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

    # Rounded node cards, each sized to its text, colored smoothly by % positive class
    node_cards = (
        alt.Chart(plot_nodes)
        .mark_rect(cornerRadius=7, stroke="#1E293B", strokeWidth=1.2)
        .encode(
            x=alt.X("card_x0:Q", scale=x_scale, axis=None),
            x2="card_x1:Q",
            y=alt.Y("card_y0:Q", scale=y_scale, axis=None),
            y2="card_y1:Q",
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
                alt.Tooltip("split_term:N", title="Split Term"),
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
            subtitle=(
                f"5-Fold CV ROC-AUC = {tree_cv_auc:.3f} • "
                + (f"Card % = share of '{pos_name}' • " if short_pct else "")
                + "Hover any node to inspect path & sample text"
            ),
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
