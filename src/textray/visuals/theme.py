"""Cohesive, publication-grade Altair theme and colorblind-safe palette for textray."""

from __future__ import annotations

from typing import Any

import altair as alt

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


def register_theme() -> None:
    """Register and enable the textray Altair theme and disable max_rows limits."""
    global _THEME_REGISTERED
    if _THEME_REGISTERED:
        return
    alt.data_transformers.disable_max_rows()
    try:
        # Altair 5.5+ preferred API
        @alt.theme.register("textray", enable=True)
        def _theme() -> alt.theme.ThemeConfig:
            return textray_theme_config()  # type: ignore[return-value]
    except AttributeError:
        # Fallback for Altair 5.2-5.4
        alt.themes.register("textray", textray_theme_config)
        alt.themes.enable("textray")
    _THEME_REGISTERED = True


def class_color_scale(pos_name: str, neg_name: str) -> alt.Scale:
    """Return a consistent color scale mapping positive/negative class names."""
    return alt.Scale(domain=[pos_name, neg_name], range=[POS_COLOR, NEG_COLOR])


def apply_theme(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """Ensure theme is registered and return chart with consistent styling."""
    register_theme()
    return chart
