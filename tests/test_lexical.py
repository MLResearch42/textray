"""Tests for summary, lexical, KWIC, and Yellowbrick-inspired diagnostics."""

from __future__ import annotations

import pytest

import textray as tr


def test_summary(ray: tr.TextRay) -> None:
    res = ray.summary()
    assert res.chart is not None
    spec = res.chart_spec()
    assert spec is not None and "$schema" in spec
    assert res.metrics["n_docs"] == 240
    assert 0.0 < res.metrics["vocab_jaccard"] <= 1.0
    assert not res.data.empty


@pytest.mark.parametrize("metric", ["log_odds", "tfidf", "counts", "chi2", "pmi"])
def test_dividing_terms_all_metrics(ray: tr.TextRay, metric: str) -> None:
    res = ray.dividing_terms(ngrams=(1, 2), metric=metric, top_n=10)  # type: ignore[arg-type]
    assert res.chart is not None
    assert res.chart_spec() is not None
    assert not res.data.empty
    assert set(res.data["ngram"].unique()).issubset({1, 2})


def test_dividing_terms_catches_august_and_masks_with_exclude(ray: tr.TextRay) -> None:
    res = ray.dividing_terms(ngrams=(1, 2, 3), view="both", top_n=15)
    assert res.chart_spec() is not None
    top_pos_terms = set(res.data[res.data["score"] > 0].head(15)["term"])
    assert any("august" in t for t in top_pos_terms)
    assert any("Date" in w.category for w in res.warnings)

    masked = ray.dividing_terms(ngrams=(1,), exclude_terms=["august", "2024"])
    assert "august" not in set(masked.data["term"])


def test_context_kwic(ray: tr.TextRay) -> None:
    res = ray.context("august", n=8)
    assert res.chart is None
    assert not res.data.empty
    assert set(res.data.columns) == {
        "doc_index",
        "class_label",
        "left_context",
        "match",
        "right_context",
    }
    assert res.metrics["urgent_matches"] > res.metrics["routine_matches"]


def test_term_frequency(ray: tr.TextRay) -> None:
    res = ray.term_frequency(top_n=20, by_class=True, compare_stopwords=True)
    assert res.chart_spec() is not None
    assert set(res.data["stage"].unique()) == {"Raw Tokens", "Stopwords Removed"}


@pytest.mark.parametrize("mode", ["corpus", "document"])
def test_dispersion(ray: tr.TextRay, mode: str) -> None:
    res = ray.dispersion(terms=["august", "page", "internal", "outage"], mode=mode)  # type: ignore[arg-type]
    assert res.chart_spec() is not None
    assert not res.data.empty
    if mode == "document":
        assert res.data["position"].between(0.0, 100.0).all()


@pytest.mark.parametrize("mode", ["all", "diff"])
def test_word_correlation(ray: tr.TextRay, mode: str) -> None:
    res = ray.word_correlation(top_n=10, mode=mode)  # type: ignore[arg-type]
    assert res.chart_spec() is not None
    assert not res.data.empty
    assert res.data["correlation"].between(-2.01, 2.01).all()


def test_pos_distribution(ray: tr.TextRay) -> None:
    res = ray.pos_distribution(backend="auto", auto_download=False)
    assert res.chart_spec() is not None
    assert not res.data.empty
    assert "pos_tag" in res.data.columns
    assert "pct_diff" in res.data.columns
