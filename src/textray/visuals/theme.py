"""Cohesive, publication-grade Altair theme and colorblind-safe palette for textray."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import altair as alt
import pandas as pd
from altair.utils.data import to_values

# Colorblind-safe high-contrast Okabe-Ito / Tailwind-inspired palette
POS_COLOR = "#2563EB"  # Cobalt blue (Positive class)
NEG_COLOR = "#D95F02"  # Burnt orange (Negative class)
NEUTRAL_COLOR = "#64748B"  # Cool slate
ACCENT_COLOR = "#0F766E"  # Deep teal
WARNING_COLOR = "#DC2626"  # Alert crimson
AMBER_COLOR = "#D97706"  # Caution amber
BG_COLOR = "#FFFFFF"
GRID_COLOR = "#E2E8F0"
TEXT_COLOR = "#0F172A"
SUBTEXT_COLOR = "#475569"

FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

_THEME_REGISTERED = False


def textray_theme_config() -> dict[str, Any]:
    """Return the Vega-Lite config dict for the textray theme."""
    return {
        "config": {
            "background": BG_COLOR,
            "font": FONT_STACK,
            "view": {"stroke": "transparent", "continuousWidth": 520, "continuousHeight": 340},
            "title": {
                "font": FONT_STACK,
                "fontSize": 15,
                "fontWeight": 600,
                "color": TEXT_COLOR,
                "subtitleFont": FONT_STACK,
                "subtitleFontSize": 12,
                "subtitleColor": SUBTEXT_COLOR,
                "anchor": "start",
                "offset": 12,
            },
            "axis": {
                "labelFont": FONT_STACK,
                "labelFontSize": 11,
                "labelColor": SUBTEXT_COLOR,
                "titleFont": FONT_STACK,
                "titleFontSize": 12,
                "titleFontWeight": 600,
                "titleColor": TEXT_COLOR,
                "titlePadding": 8,
                "gridColor": GRID_COLOR,
                "gridDash": [2, 2],
                "domainColor": "#CBD5E1",
                "tickColor": "#CBD5E1",
            },
            "legend": {
                "labelFont": FONT_STACK,
                "labelFontSize": 11,
                "labelColor": TEXT_COLOR,
                "titleFont": FONT_STACK,
                "titleFontSize": 12,
                "titleFontWeight": 600,
                "titleColor": TEXT_COLOR,
                "orient": "top",
                "symbolSize": 90,
            },
            "header": {
                "labelFont": FONT_STACK,
                "labelFontSize": 12,
                "labelFontWeight": 600,
                "labelColor": TEXT_COLOR,
                "titleFont": FONT_STACK,
                "titleFontSize": 12,
                "titleColor": SUBTEXT_COLOR,
            },
            "range": {
                "category": [
                    POS_COLOR,
                    NEG_COLOR,
                    ACCENT_COLOR,
                    AMBER_COLOR,
                    "#7C3AED",
                    NEUTRAL_COLOR,
                ],
            },
        }
    }


def register_theme(enable: bool = False) -> None:
    """Register the textray theme with Altair so you can use it on your own charts.

    textray's charts carry their styling themselves, so this is never needed for them and
    textray never calls it. ``enable=True`` also makes it Altair's active theme, which
    affects every chart in the session.
    """
    global _THEME_REGISTERED
    if not _THEME_REGISTERED:
        try:
            # Altair 5.5+ preferred API
            @alt.theme.register("textray", enable=False)
            def _theme() -> alt.theme.ThemeConfig:
                return textray_theme_config()  # type: ignore[return-value]
        except AttributeError:
            # Fallback for Altair 5.2-5.4
            alt.themes.register("textray", textray_theme_config)
        _THEME_REGISTERED = True
    if enable:
        try:
            alt.theme.enable("textray")
        except AttributeError:
            alt.themes.enable("textray")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _iter_charts(chart: Any) -> Iterator[Any]:
    """Yield a chart and every nested sub-chart (layers, concats, facet/repeat specs)."""
    yield chart
    for attr in ("layer", "hconcat", "vconcat", "concat"):
        children = getattr(chart, attr, alt.Undefined)
        if children is not alt.Undefined and isinstance(children, list):
            for child in children:
                yield from _iter_charts(child)
    spec = getattr(chart, "spec", alt.Undefined)
    if spec is not alt.Undefined and not isinstance(spec, dict):
        yield from _iter_charts(spec)


def apply_theme(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """Make a chart self-contained without touching Altair's global settings.

    - Styling: the textray theme is written into the chart's own ``config`` (any explicit
      ``configure_*`` settings on the chart win), instead of enabling a global theme.
    - Data: DataFrames are stored as inline named datasets, so large charts render without
      Altair's 5,000-row ``MaxRowsError`` and without calling ``disable_max_rows()``.
    """
    top: Any = chart  # every top-level Altair chart has .datasets and .config
    datasets: dict[str, Any] = {}
    names_by_id: dict[int, str] = {}
    for sub in _iter_charts(chart):
        data = getattr(sub, "data", alt.Undefined)
        if isinstance(data, pd.DataFrame):
            name = names_by_id.get(id(data))
            if name is None:
                name = f"textray-{uuid.uuid4().hex[:12]}"
                names_by_id[id(data)] = name
                datasets[name] = to_values(data)["values"]
            sub.data = alt.NamedData(name=name)
    if datasets:
        existing = top.datasets if top.datasets is not alt.Undefined else {}
        top.datasets = {**dict(existing), **datasets}

    current = top.config
    if isinstance(current, dict):
        current_dict = current
    else:
        current_dict = current.to_dict() if hasattr(current, "to_dict") else {}
    top.config = _deep_merge(textray_theme_config()["config"], current_dict)
    return chart


def class_color_scale(pos_name: str, neg_name: str) -> alt.Scale:
    """Return a consistent color scale mapping positive/negative class names."""
    return alt.Scale(domain=[pos_name, neg_name], range=[POS_COLOR, NEG_COLOR])
