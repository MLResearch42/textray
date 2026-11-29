"""Tests for model error diagnostics, label issues, baseline benchmarks, and HTML report."""

from __future__ import annotations

from pathlib import Path

import pytest

import textray as tr


def test_error_analysis_and_missing_pred_guard(ray: tr.TextRay, ray_no_preds: tr.TextRay) -> None:
    res = ray.error_analysis(top_n=10)
    assert res.chart_spec() is not None
    assert "roc_auc" in res.metrics
    assert res.metrics["accuracy"] > 0.5
    assert "confusion" in res.extras

    with pytest.raises(ValueError, match="requires model predictions"):
        ray_no_preds.error_analysis()


def test_label_issues_with_and_without_user_proba(
    ray: tr.TextRay, ray_no_preds: tr.TextRay
) -> None:
    res_user = ray.label_issues(top_n=15)
    assert res_user.chart_spec() is not None
    assert res_user.metrics["probability_source"] == "user y_proba"
    assert len(res_user.data) == 15

    res_cv = ray_no_preds.label_issues(top_n=15)
    assert res_cv.chart_spec() is not None
    assert "baseline" in res_cv.metrics["probability_source"]
    assert len(res_cv.data) == 15


def test_model_vs_baseline(ray: tr.TextRay, ray_no_preds: tr.TextRay) -> None:
    res = ray.model_vs_baseline()
    assert res.chart_spec() is not None
    assert set(res.data["model"]) == {
        "Your Model",
        "TF-IDF (1-2)-gram Linear",
        "Unigram BoW Linear",
        "Metadata-Only Canary",
    }

    with pytest.raises(ValueError, match="requires model predictions"):
        ray_no_preds.model_vs_baseline()


def test_full_html_report(ray: tr.TextRay, tmp_path: Path) -> None:
    out_path = tmp_path / "audit_report.html"
    html_str = ray.report(
        path=out_path,
        include_embeddings=True,
        include_pos=True,
        embedding_method="pca",
        embedding_model="tfidf-svd",
    )
    assert out_path.exists()
    assert "All Alerts &amp; Potential Issues" in html_str
    assert "vegaEmbed" in html_str
    assert "Class-Dividing Terms" in html_str
    assert "Shallow Decision Tree Surrogate" in html_str
    assert "Model Error Slice" in html_str
    # Consolidated alerts section appears at the end, after all chart sections
    assert html_str.index('id="alerts-summary"') > html_str.index("Model Error Slice")
