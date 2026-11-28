"""Jinja2-powered self-contained HTML diagnostic report generator."""

from __future__ import annotations

import html as html_lib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from textray.core.html_assets import (
    OFFLINE_HELP,
    PRINT_CSS,
    PRINT_JS,
    vega_embed_call,
    vega_script_block,
)
from textray.core.result import DiagnosticResult, _format_metric_value

_SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


class ReportHTML(str):
    """HTML report string with a compact notebook summary card.

    Behaves as an ordinary ``str`` for every string operation (``in``, ``len``, file I/O),
    while preventing Jupyter / VS Code code cells from dumping ~1 MB of raw HTML and inline
    JavaScript when ``ray.report("audit.html")`` is the last expression in a cell.
    """

    report_title: str
    output_path: Path | None
    n_sections: int
    warning_counts: dict[str, int]
    charts_offline: bool

    def __new__(
        cls,
        content: str,
        *,
        report_title: str,
        output_path: Path | None,
        n_sections: int,
        warning_counts: dict[str, int],
        charts_offline: bool,
    ) -> ReportHTML:
        obj = super().__new__(cls, content)
        obj.report_title = report_title
        obj.output_path = output_path
        obj.n_sections = n_sections
        obj.warning_counts = dict(warning_counts)
        obj.charts_offline = charts_offline
        return obj

    def _size_label(self) -> str:
        n_bytes = len(self.encode("utf-8"))
        if n_bytes >= 1_000_000:
            return f"{n_bytes / 1_000_000:.2f} MB"
        return f"{n_bytes / 1_000:.1f} KB"

    def __repr__(self) -> str:
        where = f", path={str(self.output_path)!r}" if self.output_path is not None else ""
        return (
            f"ReportHTML(title={self.report_title!r}, sections={self.n_sections}, "
            f"critical={self.warning_counts.get('critical', 0)}, "
            f"warnings={self.warning_counts.get('warning', 0)}, "
            f"size={self._size_label()!r}{where})"
        )

    def _repr_html_(self) -> str:
        path_line = (
            f'<div style="margin-top:6px;font-size:13px;color:#334155;">'
            f"Saved to <code>{html_lib.escape(str(self.output_path.resolve()))}</code></div>"
            if self.output_path is not None
            else '<div style="margin-top:6px;font-size:12px;color:#64748B;">'
            "Not written to disk (pass <code>path='report.html'</code> to save).</div>"
        )
        mode_badge = "Offline JS embedded" if self.charts_offline else "CDN JS mode"
        return (
            '<div style="font-family:system-ui,-apple-system,sans-serif;background:#FFFFFF;'
            "color:#0F172A;border:1px solid #CBD5E1;border-left:4px solid #2563EB;"
            'border-radius:8px;padding:14px 16px;">'
            f'<div style="font-size:15px;font-weight:700;color:#0F172A;">'
            f"{html_lib.escape(self.report_title)}</div>"
            f'<div style="margin-top:6px;font-size:13px;color:#475569;">'
            f"<strong>{self.n_sections}</strong> sections &bull; "
            f"<strong>{self.warning_counts.get('critical', 0)}</strong> critical &bull; "
            f"<strong>{self.warning_counts.get('warning', 0)}</strong> warnings &bull; "
            f"<strong>{self.warning_counts.get('info', 0)}</strong> info &bull; "
            f"{self._size_label()} ({mode_badge})</div>"
            f"{path_line}"
            "</div>"
        )


def build_html_report(
    results: list[DiagnosticResult],
    title: str,
    pos_name: str,
    neg_name: str,
    n_docs: int,
    output_path: str | Path | None = None,
    inline_js: bool = True,
) -> ReportHTML:
    """Compile a list of DiagnosticResults into a polished self-contained HTML report.

    With ``inline_js=True`` (and ``vl-convert-python`` installed) the chart JavaScript is
    embedded, so the file renders with no internet access.
    """
    template_dir = Path(__file__).parent / "templates"
    # Always enable autoescaping: template filename ends in .j2, which select_autoescape(["html"]) skips.
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=True,
    )
    template = env.get_template("report.html.j2")

    all_warnings: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []

    for idx, res in enumerate(results):
        for w in res.warnings:
            all_warnings.append(
                {
                    "severity": w.severity,
                    "category": w.category,
                    "message": w.message,
                    "section_name": res.name,
                    "section_title": res.title,
                }
            )
        formatted_metrics = [
            {"label": k.replace("_", " ").title(), "value": _format_metric_value(v)}
            for k, v in res.metrics.items()
        ]
        table_html = ""
        if not res.data.empty:
            preview = res.data.head(20)
            table_html = preview.to_html(index=False, border=0, classes="tr-table", escape=True)
        chart_id = f"chart-{idx}-{res.name}" if res.chart is not None else None
        sections.append(
            {
                "id": f"sec-{idx}-{res.name}",
                "name": res.name,
                "title": res.title,
                "description": res.description,
                "metrics": formatted_metrics,
                "warnings": res.warnings,
                "error": res.error,
                "error_detail": next(
                    (
                        str(w.evidence["traceback"])
                        for w in res.warnings
                        if "traceback" in w.evidence
                    ),
                    res.error,
                ),
                "chart_id": chart_id,
                # Escaped for <script>: chart data contains raw document text.
                "embed_js": (
                    vega_embed_call(chart_id, res.chart.to_json())
                    if res.chart is not None and chart_id is not None
                    else None
                ),
                "table_html": table_html,
                "total_rows": len(res.data),
            }
        )

    all_warnings.sort(key=lambda w: _SEVERITY_ORDER.get(w["severity"], 99))
    counts = {
        "critical": sum(1 for w in all_warnings if w["severity"] == "critical"),
        "warning": sum(1 for w in all_warnings if w["severity"] == "warning"),
        "info": sum(1 for w in all_warnings if w["severity"] == "info"),
    }

    vega_js, offline = vega_script_block(inline=inline_js)
    html_out = template.render(
        vega_js=vega_js,
        charts_offline=offline,
        offline_help=OFFLINE_HELP,
        print_css=PRINT_CSS,
        print_js=PRINT_JS,
        title=title,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        pos_name=pos_name,
        neg_name=neg_name,
        n_docs=f"{n_docs:,}",
        warnings=all_warnings,
        warning_counts=counts,
        sections=sections,
    )

    out_path: Path | None = None
    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html_out, encoding="utf-8")

    return ReportHTML(
        html_out,
        report_title=title,
        output_path=out_path,
        n_sections=len(sections),
        warning_counts=counts,
        charts_offline=offline,
    )
