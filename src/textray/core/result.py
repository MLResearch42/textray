"""Unified result and warning containers returned by all textray diagnostics."""

from __future__ import annotations

import html
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import altair as alt
import pandas as pd

from textray.core.html_assets import (
    OFFLINE_HELP,
    PRINT_CSS,
    vega_embed_call,
    vega_script_block,
)

Severity = Literal["info", "warning", "critical"]

_SEVERITY_COLORS: dict[str, tuple[str, str, str]] = {
    "critical": ("#FEF2F2", "#DC2626", "#991B1B"),
    "warning": ("#FFFBEB", "#D97706", "#92400E"),
    "info": ("#EFF6FF", "#2563EB", "#1E40AF"),
}


@dataclass(frozen=True)
class DiagnosticWarning:
    """Structured diagnostic finding or leakage/artifact alert."""

    severity: Severity
    category: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "evidence": self.evidence,
        }


@dataclass
class DiagnosticResult:
    """Unified return object for every textray diagnostic method.

    Attributes
    ----------
    name:
        Machine-readable diagnostic identifier (e.g. ``"dividing_terms"``).
    title:
        Human-readable title shown in notebooks and HTML reports.
    chart:
        Interactive Altair chart (``None`` for table-only diagnostics like ``context``).
    data:
        Primary tidy :class:`pandas.DataFrame` backing the diagnostic.
    metrics:
        Key scalar summary metrics computed by the diagnostic.
    warnings:
        Structured :class:`DiagnosticWarning` alerts triggered by this check.
    extras:
        Auxiliary DataFrames (e.g. trimmed outliers, leaf snippets, duplicate pairs).
    description:
        Short explanatory note shown below the title in reports and notebooks.
    error:
        Set when the diagnostic failed inside :meth:`TextRay.report`; the report shows an
        error card for it instead of stopping.
    """

    name: str
    title: str
    chart: alt.TopLevelMixin | None = None
    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[DiagnosticWarning] = field(default_factory=list)
    extras: dict[str, pd.DataFrame] = field(default_factory=dict)
    description: str = ""
    error: str | None = None

    def __repr__(self) -> str:
        n_rows, n_cols = self.data.shape
        n_warn = len(self.warnings)
        chart_status = "yes" if self.chart is not None else "no"
        metric_preview = ", ".join(
            f"{k}={_format_metric_value(v)}" for k, v in list(self.metrics.items())[:4]
        )
        return (
            f"DiagnosticResult(name={self.name!r}, rows={n_rows}x{n_cols}, "
            f"chart={chart_status}, warnings={n_warn}"
            + (f", {metric_preview}" if metric_preview else "")
            + ")"
        )

    def chart_spec(self) -> dict[str, Any] | None:
        """Return the Vega-Lite specification dictionary if a chart is present."""
        if self.chart is None:
            return None
        return self.chart.to_dict()

    def save(self, path: str | Path, **kwargs: Any) -> Path:
        """Save the diagnostic result to disk.

        Supported extensions:
        - ``.html``: Self-contained interactive HTML page.
        - ``.json``: Vega-Lite JSON specification (requires a chart).
        - ``.csv``: Primary ``data`` table as CSV.
        - ``.png`` / ``.svg`` / ``.pdf``: Static chart export (requires ``vl-convert-python``).
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()

        if suffix == ".csv":
            self.data.to_csv(out, index=False, **kwargs)
            return out

        if suffix == ".html":
            out.write_text(self._to_standalone_html(), encoding="utf-8")
            return out

        if suffix == ".json":
            if self.chart is None:
                payload = {
                    "name": self.name,
                    "title": self.title,
                    "metrics": self.metrics,
                    "warnings": [w.to_dict() for w in self.warnings],
                    "data": self.data.to_dict(orient="records"),
                }
                out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            else:
                out.write_text(self.chart.to_json(indent=2), encoding="utf-8")
            return out

        if suffix in {".png", ".svg", ".pdf"}:
            if self.chart is None:
                raise ValueError(
                    f"Cannot export {suffix} because diagnostic '{self.name}' has no chart."
                )
            try:
                self.chart.save(str(out), **kwargs)
            except Exception as exc:  # pragma: no cover - depends on optional vl-convert
                raise RuntimeError(
                    f"Exporting to {suffix} requires `vl-convert-python`. "
                    "Install it with: `pip install textray[export]`"
                ) from exc
            return out

        raise ValueError(
            f"Unsupported export extension '{suffix}'. "
            "Use one of: .html, .json, .csv, .png, .svg, .pdf."
        )

    def _render_warnings_html(self) -> str:
        if not self.warnings:
            return ""
        items = []
        for w in self.warnings:
            bg, border, fg = _SEVERITY_COLORS.get(w.severity, _SEVERITY_COLORS["info"])
            badge = html.escape(w.severity.upper())
            cat = html.escape(w.category)
            msg = html.escape(w.message)
            items.append(
                f'<div style="background:{bg};border-left:4px solid {border};color:{fg};'
                f'padding:8px 12px;margin:6px 0;border-radius:4px;font-size:13px;">'
                f"<strong>[{badge}] {cat}:</strong> {msg}</div>"
            )
        return "".join(items)

    def _render_metrics_html(self) -> str:
        if not self.metrics:
            return ""
        pills = []
        for k, v in self.metrics.items():
            label = html.escape(k.replace("_", " ").title())
            val = html.escape(_format_metric_value(v))
            pills.append(
                '<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;'
                'padding:6px 10px;min-width:110px;">'
                f'<div style="font-size:11px;color:#64748B;text-transform:uppercase;'
                f'letter-spacing:0.04em;">{label}</div>'
                f'<div style="font-size:15px;font-weight:600;color:#0F172A;">{val}</div>'
                "</div>"
            )
        return (
            '<div style="display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 14px 0;">'
            + "".join(pills)
            + "</div>"
        )

    def _render_table_html(self, max_rows: int = 25) -> str:
        if self.data.empty:
            return (
                '<div style="background:#FFFFFF;color:#64748B;border:1px solid #E2E8F0;'
                'border-radius:8px;padding:12px 16px;font-size:13px;">No rows to display.</div>'
            )
        preview = self.data.head(max_rows)
        table_html = preview.to_html(index=False, border=0, classes="textray-table", escape=True)
        note = ""
        if len(self.data) > max_rows:
            note = (
                f'<p style="color:#64748B;font-size:12px;margin:8px 0 0 0;">'
                f"Showing {max_rows} of {len(self.data):,} rows. Access full table via <code>.data</code>.</p>"
            )
        return (
            "<style>"
            ".textray-table{border-collapse:collapse;width:100%;font-size:13px;background:#FFFFFF;}"
            ".textray-table th{background:#F1F5F9;color:#0F172A;text-align:left;padding:7px 10px;"
            "border-bottom:2px solid #CBD5E1;font-weight:600;}"
            ".textray-table td{background:#FFFFFF;padding:6px 10px;border-bottom:1px solid #E2E8F0;"
            "color:#1E293B;vertical-align:top;}"
            ".textray-table tr:hover td{background:#F8FAFC;}"
            "</style>"
            '<div style="background:#FFFFFF;color:#0F172A;border:1px solid #E2E8F0;'
            'border-radius:8px;padding:12px 14px;overflow-x:auto;">'
            f"{table_html}{note}</div>"
        )

    def _header_html(self, *, as_card: bool = True) -> str:
        """Title, description, warnings and metrics (everything except the chart/table)."""
        desc = (
            f'<p style="margin:0 0 8px 0;color:#475569;font-size:13px;">'
            f"{html.escape(self.description)}</p>"
            if self.description
            else ""
        )
        card_style = (
            "font-family:system-ui,-apple-system,sans-serif;background:#FFFFFF;color:#0F172A;"
            "border:1px solid #E2E8F0;border-radius:8px;padding:14px 16px;margin-bottom:8px;"
            if as_card
            else "font-family:system-ui,-apple-system,sans-serif;color:#0F172A;"
        )
        return (
            f'<div style="{card_style}">'
            f'<h3 style="margin:0 0 4px 0;font-size:17px;color:#0F172A;">{html.escape(self.title)}</h3>'
            f"{desc}{self._render_warnings_html()}{self._render_metrics_html()}</div>"
        )

    def _ipython_display_(self) -> None:
        """Notebook display for VS Code code cells, JupyterLab, and classic Notebook.

        - If the user has explicitly selected a non-default Altair renderer (e.g.
          ``alt.renderers.enable("svg")`` or ``"png"``), displays the styled header card
          and delegates the chart to Altair.
        - Otherwise, renders a single self-contained light card using the bundled offline
          Vega/Vega-Lite JavaScript (from ``vl-convert-python``), so charts render reliably
          in VS Code Dark/Light themes with zero internet access.
        """
        from IPython.display import HTML, display

        if self.chart is None:
            display(HTML(self._header_html(as_card=True) + self._render_table_html()))
            return

        active_renderer = getattr(alt.renderers, "active", "default")
        if active_renderer != "default":
            display(HTML(self._header_html(as_card=True)))
            display(self.chart)
            return

        script_block, offline = vega_script_block(inline=True)
        if offline:
            display(HTML(self._render_inline_card_html(script_block)))
        else:
            display(HTML(self._header_html(as_card=True)))
            display(self.chart)

    def _render_inline_card_html(self, script_block: str) -> str:
        assert self.chart is not None
        div_id = f"textray-chart-{uuid.uuid4().hex[:10]}"
        return (
            '<div style="font-family:system-ui,-apple-system,sans-serif;background:#FFFFFF;'
            'color:#0F172A;border:1px solid #E2E8F0;border-radius:8px;padding:14px 16px;">'
            f"{self._header_html(as_card=False)}"
            f'<div id="{div_id}" style="margin-top:8px;overflow-x:auto;"></div>'
            f"{script_block}"
            f"<script>{vega_embed_call(div_id, self.chart.to_json())}</script>"
            "</div>"
        )

    def _repr_html_(self) -> str:
        """Self-contained HTML for front-ends that don't use IPython's display hooks."""
        if self.chart is None:
            return self._header_html(as_card=True) + self._render_table_html()
        script_block, _ = vega_script_block(inline=True)
        return self._render_inline_card_html(script_block)

    def _to_standalone_html(self, inline_js: bool = True) -> str:
        div_id = f"textray-chart-{uuid.uuid4().hex[:10]}"
        script_block, offline = vega_script_block(inline=inline_js)
        chart_block = ""
        if self.chart is not None:
            chart_block = (
                f'<div id="{div_id}" class="chart-box"></div>'
                f"<script>{vega_embed_call(div_id, self.chart.to_json())}</script>"
            )
        notice = (
            ""
            if offline or self.chart is None
            else f'<p class="no-print" style="color:#92400E;font-size:13px;">{OFFLINE_HELP}</p>'
        )
        table_block = self._render_table_html(max_rows=50)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(self.title)} — textray</title>
  {script_block}
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1180px; margin: 28px auto;
           padding: 0 24px; color: #0F172A; background: #FFFFFF; line-height: 1.5; }}
    .chart-box {{ margin: 18px 0 24px 0; overflow-x: auto; }}
    h1 {{ font-size: 22px; margin-bottom: 4px; }}
    h2 {{ font-size: 16px; margin-top: 24px; color: #334155; }}
    {PRINT_CSS}
  </style>
</head>
<body>
  <h1>{html.escape(self.title)}</h1>
  <p style="color:#475569;margin-top:0;">{html.escape(self.description)}</p>
  {notice}
  {self._render_warnings_html()}
  {self._render_metrics_html()}
  {chart_block}
  <h2>Data Table</h2>
  {table_block}
</body>
</html>
"""


def _format_metric_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:,.1f}"
        return f"{value:.3f}"
    return str(value)
