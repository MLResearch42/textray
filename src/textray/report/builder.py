"""Jinja2-powered self-contained HTML diagnostic report generator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from textray.core.result import DiagnosticResult, _format_metric_value

_SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


def build_html_report(
    results: list[DiagnosticResult],
    title: str,
    pos_name: str,
    neg_name: str,
    n_docs: int,
    output_path: str | Path | None = None,
) -> str:
    """Compile a list of DiagnosticResults into a polished self-contained HTML report."""
    template_dir = Path(__file__).parent / "templates"
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(["html", "xml"]),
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
        sections.append(
            {
                "id": f"sec-{idx}-{res.name}",
                "name": res.name,
                "title": res.title,
                "description": res.description,
                "metrics": formatted_metrics,
                "warnings": res.warnings,
                "chart_id": f"chart-{idx}-{res.name}" if res.chart is not None else None,
                "chart_spec": res.chart.to_json() if res.chart is not None else None,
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

    html_out = template.render(
        title=title,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        pos_name=pos_name,
        neg_name=neg_name,
        n_docs=f"{n_docs:,}",
        warnings=all_warnings,
        warning_counts=counts,
        sections=sections,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html_out, encoding="utf-8")

    return html_out
