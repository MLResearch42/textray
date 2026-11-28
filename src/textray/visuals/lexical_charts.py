"""Altair charts for summary, lexical, and Yellowbrick-inspired text diagnostics."""

from __future__ import annotations

from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from textray.visuals.theme import (
    NEG_COLOR,
    NEUTRAL_COLOR,
    POS_COLOR,
    apply_theme,
    class_color_scale,
)


def build_summary_chart(
    n_pos: int,
    n_neg: int,
    pos_name: str,
    neg_name: str,
    drift_df: pd.DataFrame,
    overall_pos_rate: float,
) -> alt.HConcatChart:
    """Build side-by-side class balance bar chart and row-order class-rate drift chart."""
    bal_df = pd.DataFrame(
        [
            {"class_label": pos_name, "count": n_pos, "share": n_pos / max(n_pos + n_neg, 1) * 100},
            {"class_label": neg_name, "count": n_neg, "share": n_neg / max(n_pos + n_neg, 1) * 100},
        ]
    )
    color_scale = class_color_scale(pos_name, neg_name)

    bal_bars = (
        alt.Chart(bal_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=56)
        .encode(
            x=alt.X("class_label:N", title="Class", sort=[pos_name, neg_name]),
            y=alt.Y("count:Q", title="Documents"),
            color=alt.Color("class_label:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("class_label:N", title="Class"),
                alt.Tooltip("count:Q", title="Documents", format=","),
                alt.Tooltip("share:Q", title="Share (%)", format=".1f"),
            ],
        )
    )
    bal_text = bal_bars.mark_text(dy=-8, fontSize=11, fontWeight=600, color="#0F172A").encode(
        text=alt.Text("count:Q", format=","),
        color=alt.value("#0F172A"),
    )
    left = (bal_bars + bal_text).properties(width=220, height=220, title="Class Balance")

    drift_line = (
        alt.Chart(drift_df)
        .mark_line(color=POS_COLOR, strokeWidth=2.5, point=alt.OverlayMarkDef(size=65, filled=True))
        .encode(
            x=alt.X("row_bin:O", title="Dataset Row-Order Bin (Early → Late)"),
            y=alt.Y(
                "pos_rate:Q",
                title=f"'{pos_name}' Share",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"),
            ),
            tooltip=[
                alt.Tooltip("bin_label:N", title="Bin"),
                alt.Tooltip("n_docs:Q", title="Docs in Bin", format=","),
                alt.Tooltip("pos_rate:Q", title=f"{pos_name} Share", format=".1%"),
            ],
        )
    )
    ref_line = (
        alt.Chart(pd.DataFrame({"y": [overall_pos_rate]}))
        .mark_rule(color=NEUTRAL_COLOR, strokeDash=[4, 4], strokeWidth=1.5)
        .encode(y="y:Q")
    )
    right = (drift_line + ref_line).properties(
        width=360,
        height=220,
        title=f"Row-Order Stability ('{pos_name}' Rate Across Rows)",
    )
    return apply_theme(alt.hconcat(left, right, spacing=28))  # type: ignore[return-value]


def build_dividing_terms_chart(
    per_ngram_top: dict[int, pd.DataFrame],
    full_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    metric: str,
    view: Literal["bars", "scatter", "both"] = "bars",
) -> alt.TopLevelMixin | None:
    """Build stacked diverging n-gram charts and/or Scattertext-style scatterplot."""
    if full_df.empty or not per_ngram_top:
        return None

    color_scale = class_color_scale(pos_name, neg_name)
    metric_label = {
        "log_odds": "Log-Odds Z-Score (Informative Prior)",
        "tfidf": "Mean TF-IDF Difference (Pos − Neg)",
        "counts": "Rate Difference per 1k Tokens (Pos − Neg)",
        "chi2": "Signed Chi-Squared Statistic",
        "pmi": "Log2 PMI Difference (Pos − Neg)",
    }.get(metric, metric)

    ngram_names = {1: "Unigrams (1-gram)", 2: "Bigrams (2-gram)", 3: "Trigrams (3-gram)"}

    bar_panels: list[alt.LayerChart] = []
    for n, df_n in sorted(per_ngram_top.items()):
        if df_n.empty:
            continue
        sorted_df = df_n.sort_values("score", ascending=False)
        height = max(240, min(680, len(sorted_df) * 16 + 40))

        bars = (
            alt.Chart(sorted_df)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                y=alt.Y(
                    "term:N",
                    sort=alt.EncodingSortField(field="score", order="descending"),
                    title=None,
                ),
                x=alt.X("score:Q", title=metric_label),
                color=alt.Color("dominant_class:N", scale=color_scale, title="Dominant Class"),
                tooltip=[
                    alt.Tooltip("term:N", title="Term"),
                    alt.Tooltip("dominant_class:N", title="Class"),
                    alt.Tooltip("score:Q", title=metric_label, format=".3f"),
                    alt.Tooltip("pos_doc_pct:Q", title=f"% {pos_name} Docs", format=".1f"),
                    alt.Tooltip("neg_doc_pct:Q", title=f"% {neg_name} Docs", format=".1f"),
                    alt.Tooltip("pos_count:Q", title=f"{pos_name} Count", format=","),
                    alt.Tooltip("neg_count:Q", title=f"{neg_name} Count", format=","),
                    alt.Tooltip("example_snippet:N", title="Sample Text"),
                ],
            )
        )
        zero_rule = (
            alt.Chart(pd.DataFrame({"x": [0]}))
            .mark_rule(color="#334155", strokeWidth=1)
            .encode(x="x:Q")
        )
        panel = (bars + zero_rule).properties(
            width=560,
            height=height,
            title=ngram_names.get(n, f"{n}-grams"),
        )
        bar_panels.append(panel)

    bars_chart: alt.LayerChart | alt.VConcatChart | None = None
    if bar_panels:
        bars_chart = bar_panels[0] if len(bar_panels) == 1 else alt.vconcat(*bar_panels, spacing=24)

    scatter_chart: alt.LayerChart | None = None
    if view in {"scatter", "both"}:
        # Cap scatter points to top 400 by abs score + top 200 by frequency for crisp rendering
        top_score = full_df.reindex(full_df["score"].abs().sort_values(ascending=False).index).head(
            400
        )
        top_freq = full_df.nlargest(200, "total_count")
        scat_df = pd.concat([top_score, top_freq]).drop_duplicates(subset=["term", "ngram"]).copy()
        scat_df["log_freq"] = np.log10(scat_df["total_count"].clip(lower=1))

        # Greedily select non-overlapping labels in normalized (x, y) plot coordinates so
        # co-occurring n-grams at identical coordinates never pile on top of each other.
        x_span = max(float(scat_df["log_freq"].max() - scat_df["log_freq"].min()), 1e-6)
        y_span = max(float(scat_df["score"].max() - scat_df["score"].min()), 1e-6)
        x_min_val = float(scat_df["log_freq"].min())
        y_min_val = float(scat_df["score"].min())

        chosen_indices: list[int] = []
        placed_boxes: list[tuple[float, float, float]] = []
        for subset in (
            scat_df[scat_df["score"] > 0].sort_values("score", ascending=False),
            scat_df[scat_df["score"] < 0].sort_values("score", ascending=True),
        ):
            picked = 0
            for idx, row in subset.iterrows():
                if picked >= 6:
                    break
                nx = (float(row["log_freq"]) - x_min_val) / x_span
                ny = (float(row["score"]) - y_min_val) / y_span
                half_w = max(0.09, min(0.24, len(str(row["term"])) * 0.011))
                if any(
                    abs(nx - px) < (half_w + pw) and abs(ny - py) < 0.085
                    for px, py, pw in placed_boxes
                ):
                    continue
                chosen_indices.append(int(idx))
                placed_boxes.append((nx, ny, half_w))
                picked += 1

        label_df = scat_df.loc[chosen_indices].copy() if chosen_indices else scat_df.head(0).copy()

        pts = (
            alt.Chart(scat_df)
            .mark_circle(opacity=0.72, stroke="#FFFFFF", strokeWidth=0.6)
            .encode(
                x=alt.X("log_freq:Q", title="Log10 Total Frequency"),
                y=alt.Y("score:Q", title=metric_label),
                size=alt.Size("total_count:Q", scale=alt.Scale(range=[30, 320]), legend=None),
                color=alt.Color("dominant_class:N", scale=color_scale, title="Dominant Class"),
                tooltip=[
                    alt.Tooltip("term:N", title="Term"),
                    alt.Tooltip("ngram:O", title="N-gram"),
                    alt.Tooltip("score:Q", title=metric_label, format=".3f"),
                    alt.Tooltip("total_count:Q", title="Total Count", format=","),
                    alt.Tooltip("pos_doc_pct:Q", title=f"% {pos_name} Docs", format=".1f"),
                    alt.Tooltip("neg_doc_pct:Q", title=f"% {neg_name} Docs", format=".1f"),
                    alt.Tooltip("example_snippet:N", title="Sample Text"),
                ],
            )
            .interactive()
        )
        labels = (
            alt.Chart(label_df)
            .mark_text(dy=-9, fontSize=10, fontWeight=600, color="#0F172A")
            .encode(x="log_freq:Q", y="score:Q", text="term:N")
        )
        zero_h = (
            alt.Chart(pd.DataFrame({"y": [0]}))
            .mark_rule(color=NEUTRAL_COLOR, strokeDash=[4, 4])
            .encode(y="y:Q")
        )
        scatter_chart = (pts + zero_h + labels).properties(
            width=600,
            height=380,
            title="Term Frequency vs. Class Distinctiveness",
        )

    if view == "bars":
        return apply_theme(bars_chart) if bars_chart is not None else None
    if view == "scatter":
        return apply_theme(scatter_chart) if scatter_chart is not None else None
    if bars_chart is not None and scatter_chart is not None:
        return apply_theme(alt.vconcat(scatter_chart, bars_chart, spacing=28))
    return apply_theme(bars_chart or scatter_chart)  # type: ignore[arg-type]


def build_term_frequency_chart(
    data_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    by_class: bool = True,
    compare_stopwords: bool = False,
) -> alt.TopLevelMixin | None:
    """Build Yellowbrick-style token frequency distribution chart."""
    if data_df.empty:
        return None

    color_scale = class_color_scale(pos_name, neg_name)

    def _single_panel(sub: pd.DataFrame, title: str) -> alt.Chart:
        height = max(240, min(620, len(sub) * 18 + 30))
        order = sub.sort_values("total_count", ascending=False)["term"].tolist()
        if by_class:
            melted = sub.melt(
                id_vars=["term", "total_count", "doc_pct"],
                value_vars=["pos_count", "neg_count"],
                var_name="cls_key",
                value_name="count",
            )
            melted["class_label"] = melted["cls_key"].map(
                {"pos_count": pos_name, "neg_count": neg_name}
            )
            return (
                alt.Chart(melted)
                .mark_bar(cornerRadiusEnd=2)
                .encode(
                    y=alt.Y("term:N", sort=order, title=None),
                    x=alt.X("count:Q", title="Token Frequency"),
                    color=alt.Color("class_label:N", scale=color_scale, title="Class"),
                    tooltip=[
                        alt.Tooltip("term:N", title="Token"),
                        alt.Tooltip("class_label:N", title="Class"),
                        alt.Tooltip("count:Q", title="Class Count", format=","),
                        alt.Tooltip("total_count:Q", title="Total Count", format=","),
                        alt.Tooltip("doc_pct:Q", title="Doc Freq (%)", format=".1f"),
                    ],
                )
                .properties(width=460 if compare_stopwords else 560, height=height, title=title)
            )
        return (
            alt.Chart(sub)
            .mark_bar(color=POS_COLOR, cornerRadiusEnd=2)
            .encode(
                y=alt.Y("term:N", sort=order, title=None),
                x=alt.X("total_count:Q", title="Token Frequency"),
                tooltip=[
                    alt.Tooltip("term:N", title="Token"),
                    alt.Tooltip("total_count:Q", title="Count", format=","),
                    alt.Tooltip("doc_pct:Q", title="Doc Freq (%)", format=".1f"),
                ],
            )
            .properties(width=460 if compare_stopwords else 560, height=height, title=title)
        )

    if compare_stopwords and "stage" in data_df.columns and data_df["stage"].nunique() > 1:
        panels = [
            _single_panel(data_df[data_df["stage"] == stg], str(stg))
            for stg in ["Raw Tokens", "Stopwords Removed"]
            if (data_df["stage"] == stg).any()
        ]
        return apply_theme(alt.hconcat(*panels, spacing=24))

    return apply_theme(_single_panel(data_df, "Top Corpus Token Frequencies"))


def build_dispersion_chart(
    plot_df: pd.DataFrame,
    terms: list[str],
    pos_name: str,
    neg_name: str,
    mode: Literal["corpus", "document"],
    n_docs: int,
) -> alt.TopLevelMixin | None:
    """Build Yellowbrick-style lexical dispersion plot with interactive class isolation."""
    if plot_df.empty:
        return None

    color_scale = class_color_scale(pos_name, neg_name)
    selection = alt.selection_point(fields=["class_label"], bind="legend")

    x_title = (
        f"Document Index Across Corpus (0 to {n_docs - 1:,})"
        if mode == "corpus"
        else "Relative Position Within Document (0% = Start/Header → 100% = End/Footer)"
    )
    x_scale = (
        alt.Scale(domain=[0, max(n_docs - 1, 1)])
        if mode == "corpus"
        else alt.Scale(domain=[0, 100])
    )
    height = max(200, len(terms) * 34 + 40)

    chart = (
        alt.Chart(plot_df)
        .mark_tick(thickness=2.2, size=18)
        .encode(
            x=alt.X("position:Q", title=x_title, scale=x_scale),
            y=alt.Y("term:N", sort=terms, title="Target Term"),
            yOffset=alt.YOffset("class_label:N", sort=[pos_name, neg_name]),
            color=alt.Color(
                "class_label:N", scale=color_scale, title="Class (Click Legend to Isolate)"
            ),
            opacity=alt.condition(selection, alt.value(0.85), alt.value(0.12)),
            tooltip=[
                alt.Tooltip("term:N", title="Term"),
                alt.Tooltip("class_label:N", title="Class"),
                alt.Tooltip("doc_index:N", title="Row (DataFrame index)"),
                alt.Tooltip(
                    "position:Q", title="Position", format=".1f" if mode == "document" else ","
                ),
                alt.Tooltip("snippet:N", title="Snippet"),
            ],
        )
        .add_params(selection)
        .properties(
            width=640,
            height=height,
            title="Lexical Dispersion Plot",
        )
    )
    return apply_theme(chart)


def build_word_correlation_chart(
    corr_df: pd.DataFrame,
    terms: list[str],
    subtitle: str,
    annotate: bool = True,
) -> alt.TopLevelMixin | None:
    """Build Yellowbrick-style word co-occurrence correlation heatmap."""
    if corr_df.empty:
        return None

    size = max(320, min(620, len(terms) * 32))
    base = alt.Chart(corr_df).encode(
        x=alt.X("term_b:N", sort=terms, title=None, axis=alt.Axis(labelAngle=-40)),
        y=alt.Y("term_a:N", sort=terms, title=None),
    )

    heatmap = base.mark_rect(stroke="#FFFFFF", strokeWidth=0.8).encode(
        color=alt.Color(
            "correlation:Q",
            title="Correlation",
            scale=alt.Scale(
                domain=[-1.0, 0.0, 1.0],
                range=[NEG_COLOR, "#F8FAFC", POS_COLOR],
            ),
        ),
        tooltip=[
            alt.Tooltip("term_a:N", title="Term A"),
            alt.Tooltip("term_b:N", title="Term B"),
            alt.Tooltip("correlation:Q", title="Correlation", format="+.3f"),
        ],
    )

    if annotate:
        text = base.mark_text(fontSize=9).encode(
            text=alt.Text("correlation:Q", format=".2f"),
            color=alt.condition(
                "abs(datum.correlation) > 0.55",
                alt.value("#FFFFFF"),
                alt.value("#0F172A"),
            ),
        )
        chart: alt.TopLevelMixin = (heatmap + text).properties(
            width=size,
            height=size,
            title=alt.Title("Word Co-Occurrence Correlation", subtitle=subtitle),
        )
    else:
        chart = heatmap.properties(
            width=size,
            height=size,
            title=alt.Title("Word Co-Occurrence Correlation", subtitle=subtitle),
        )

    return apply_theme(chart)


def build_pos_chart(
    pos_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    normalize: bool,
    backend_label: str,
) -> alt.TopLevelMixin | None:
    """Build Yellowbrick PosTagVisualizer grouped comparison + shift chart."""
    if pos_df.empty:
        return None

    color_scale = class_color_scale(pos_name, neg_name)
    order = pos_df["pos_tag"].tolist()

    val_cols = ["pos_pct", "neg_pct"] if normalize else ["pos_count", "neg_count"]
    melted = pos_df.melt(
        id_vars=["pos_tag", "pct_diff"],
        value_vars=val_cols,
        var_name="cls_key",
        value_name="value",
    )
    melted["class_label"] = melted["cls_key"].map({val_cols[0]: pos_name, val_cols[1]: neg_name})

    left = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            y=alt.Y("pos_tag:N", sort=order, title="Universal POS Tag"),
            yOffset=alt.YOffset("class_label:N", sort=[pos_name, neg_name]),
            x=alt.X("value:Q", title="Share of Tokens (%)" if normalize else "Token Count"),
            color=alt.Color("class_label:N", scale=color_scale, title="Class"),
            tooltip=[
                alt.Tooltip("pos_tag:N", title="POS Tag"),
                alt.Tooltip("class_label:N", title="Class"),
                alt.Tooltip(
                    "value:Q",
                    title="Share (%)" if normalize else "Count",
                    format=".2f" if normalize else ",",
                ),
                alt.Tooltip("pct_diff:Q", title="Pos − Neg (pp)", format="+.2f"),
            ],
        )
        .properties(width=380, height=340, title=f"POS Distribution ({backend_label})")
    )

    diff_df = pos_df.copy()
    diff_df["dominant_class"] = np.where(diff_df["pct_diff"] >= 0, pos_name, neg_name)
    diff_bars = (
        alt.Chart(diff_df)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            y=alt.Y("pos_tag:N", sort=order, title=None, axis=alt.Axis(labels=False)),
            x=alt.X("pct_diff:Q", title=f"Difference ({pos_name} − {neg_name}, pp)"),
            color=alt.Color("dominant_class:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("pos_tag:N", title="POS Tag"),
                alt.Tooltip("pos_pct:Q", title=f"{pos_name} (%)", format=".2f"),
                alt.Tooltip("neg_pct:Q", title=f"{neg_name} (%)", format=".2f"),
                alt.Tooltip("pct_diff:Q", title="Diff (pp)", format="+.2f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#334155").encode(x="x:Q")
    right = (diff_bars + zero_rule).properties(width=200, height=340, title="Class Shift (pp)")

    return apply_theme(alt.hconcat(left, right, spacing=16))
