"""Tests for surface canary, pattern/boundary audit, shortcut ablation, and duplicates."""

from __future__ import annotations

import textray as tr


def test_surface_audit_flags_metadata_leakage(ray: tr.TextRay) -> None:
    res = ray.surface_audit()
    assert res.chart_spec() is not None
    assert res.metrics["metadata_canary_auc"] > 0.70
    assert any(w.category == "Metadata-Only Leakage Canary" for w in res.warnings)
    assert "document_features" in res.extras


def test_pattern_audit_catches_dates_and_boundaries(ray: tr.TextRay) -> None:
    res = ray.pattern_audit(boundary_tokens=5)
    assert res.chart_spec() is not None
    pat_map = dict(zip(res.data["pattern"], res.data["pct_gap"], strict=False))
    assert pat_map["page_numbers"] > 25.0
    assert pat_map["bracketed_tags"] > 25.0
    assert len(res.warnings) >= 1
    assert not res.extras["header_terms"].empty
    assert not res.extras["footer_terms"].empty


def test_shortcut_ablation(ray: tr.TextRay) -> None:
    res = ray.shortcut_ablation(exclude_terms=["august", "internal", "escalation"])
    assert res.chart_spec() is not None
    assert res.metrics["baseline_auc"] > 0.85
    assert "Without Custom exclude_terms" in set(res.data["scenario"])


def test_duplicates_detects_exact_conflicts_and_split_leaks(ray: tr.TextRay) -> None:
    res = ray.duplicates(near_threshold=0.92)
    assert res.chart_spec() is not None
    assert res.metrics["exact_pairs"] >= 1
    assert res.metrics["label_conflicts"] >= 1
    assert res.metrics["split_leak_pairs"] >= 1
    categories = {w.category for w in res.warnings}
    assert "Contradictory Duplicate Labels" in categories
    assert "Train/Test Split Leakage" in categories
