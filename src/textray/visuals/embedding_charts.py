"""Altair interactive 2D semantic embedding map with class isolation and marginal densities."""

from __future__ import annotations

import warnings

import altair as alt
import pandas as pd

from textray.visuals.theme import apply_theme, class_color_scale


def build_embedding_map_chart(
    plot_df: pd.DataFrame,
    pos_name: str,
    neg_name: str,
    method_label: str,
    backend_label: str,
    n_trimmed: int = 0,
    show_density: bool = False,
) -> alt.TopLevelMixin | None:
    """Build interactive 2D scatter plot with legend click-to-isolate and optional marginal densities."""
    if plot_df.empty:
        return None

    color_scale = class_color_scale(pos_name, neg_name)
    legend_sel = alt.selection_point(name="class_isolate", fields=["class_label"], bind="legend")

    tooltips: list[alt.Tooltip] = [
        alt.Tooltip("doc_index:N", title="Row (DataFrame index)"),
        alt.Tooltip("class_label:N", title="Class"),
        alt.Tooltip("local_purity:Q", title="10-NN Purity", format=".2f"),
        alt.Tooltip("word_count:Q", title="Words", format=","),
    ]
    if "outcome" in plot_df.columns:
        tooltips.append(alt.Tooltip("outcome:N", title="Model Outcome"))
    if "y_proba" in plot_df.columns:
        tooltips.append(alt.Tooltip("y_proba:Q", title="Pred Proba", format=".3f"))
    tooltips.append(alt.Tooltip("snippet:N", title="Text Snippet"))

    trim_note = f" • {n_trimmed:,} extreme outliers trimmed" if n_trimmed > 0 else ""
    subtitle = (
        f"Backend: {backend_label}{trim_note} • Click legend to isolate class • Scroll/drag to zoom"
    )

    x_dom = [float(plot_df["x"].min()), float(plot_df["x"].max())]
    y_dom = [float(plot_df["y"].min()), float(plot_df["y"].max())]
    x_pad = max(0.05 * (x_dom[1] - x_dom[0]), 0.1)
    y_pad = max(0.05 * (y_dom[1] - y_dom[0]), 0.1)
    x_scale = alt.Scale(domain=[x_dom[0] - x_pad, x_dom[1] + x_pad])
    y_scale = alt.Scale(domain=[y_dom[0] - y_pad, y_dom[1] + y_pad])

    legend_cfg = alt.Legend(title="Class (Click to Isolate)", orient="top")
    scatter = (
        alt.Chart(plot_df)
        .mark_circle(size=46, stroke="#FFFFFF", strokeWidth=0.4)
        .encode(
            x=alt.X("x:Q", title=f"{method_label} 1", scale=x_scale),
            y=alt.Y("y:Q", title=f"{method_label} 2", scale=y_scale),
            color=alt.Color("class_label:N", scale=color_scale, legend=legend_cfg),
            opacity=alt.condition(legend_sel, alt.value(0.78), alt.value(0.07)),
            tooltip=tooltips,
        )
        .interactive()
        .properties(width=580, height=440)
    )

    if not show_density:
        return apply_theme(
            scatter.add_params(legend_sel).properties(
                title=alt.Title(f"Semantic Embedding Map ({method_label})", subtitle=subtitle)
            )
        )

    top_density = (
        alt.Chart(plot_df)
        .transform_density("x", as_=["x", "density"], groupby=["class_label"])
        .mark_area(opacity=0.38)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("density:Q", stack=None, axis=None),
            color=alt.Color("class_label:N", scale=color_scale, legend=legend_cfg),
            opacity=alt.condition(legend_sel, alt.value(0.45), alt.value(0.05)),
        )
        .properties(width=580, height=70)
    )

    right_density = (
        alt.Chart(plot_df)
        .transform_density("y", as_=["y", "density"], groupby=["class_label"])
        .mark_area(opacity=0.38, orient="horizontal")
        .encode(
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            x=alt.X("density:Q", stack=None, axis=None),
            color=alt.Color("class_label:N", scale=color_scale, legend=legend_cfg),
            opacity=alt.condition(legend_sel, alt.value(0.45), alt.value(0.05)),
        )
        .properties(width=70, height=440)
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Automatically deduplicated selection parameter")
        combined = (
            alt.vconcat(
                top_density,
                alt.hconcat(scatter, right_density, spacing=8),
                spacing=8,
                title=alt.Title(f"Semantic Embedding Map ({method_label})", subtitle=subtitle),
            )
            .add_params(legend_sel)
            .resolve_legend(color="shared")
        )
    return apply_theme(combined)
