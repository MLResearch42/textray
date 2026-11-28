"""Tests for decision tree, linear drivers, and 2D semantic embedding maps."""

from __future__ import annotations

import numpy as np
import pytest

import textray as tr


@pytest.mark.parametrize("rep", ["tfidf", "count"])
def test_decision_tree_and_peeling(ray: tr.TextRay, rep: str) -> None:
    res = ray.decision_tree(max_depth=3, representation=rep)  # type: ignore[arg-type]
    assert res.chart_spec() is not None
    assert not res.data.empty
    assert res.metrics["n_leaves"] >= 2
    assert "nodes" in res.extras and "edges" in res.extras

    # Peel away root term and verify new root changes
    root = res.metrics["root_split_term"]
    peeled = ray.decision_tree(max_depth=3, representation=rep, exclude_terms=[root])  # type: ignore[arg-type]
    assert peeled.metrics["root_split_term"] != root


@pytest.mark.parametrize("penalty", ["l1", "l2"])
def test_linear_drivers(ray: tr.TextRay, penalty: str) -> None:
    res = ray.linear_drivers(top_n=12, penalty=penalty)  # type: ignore[arg-type]
    assert res.chart_spec() is not None
    assert not res.data.empty
    assert res.metrics["linear_cv_auc"] > 0.80


def test_embedding_map_tfidf_svd_pca_and_outlier_trim(ray: tr.TextRay) -> None:
    res = ray.embedding_map(
        method="pca",
        model="tfidf-svd",
        outlier_quantile=0.05,
        show_density=True,
    )
    assert res.chart_spec() is not None
    assert 0.0 <= res.metrics["knn_purity"] <= 1.0
    assert res.metrics["outliers_trimmed"] > 0
    assert len(res.extras["outliers"]) == res.metrics["outliers_trimmed"]
    assert "outcome" in res.data.columns


def test_embedding_map_precomputed_and_custom_encoder(ray: tr.TextRay) -> None:
    rng = np.random.default_rng(7)
    n = len(ray.dataset.texts)
    # Separable synthetic embeddings in opposite hemispheres
    emb = rng.normal(0.0, 0.4, size=(n, 16)).astype(np.float32)
    emb[ray.dataset.y == 1, 0] += 3.0
    emb[ray.dataset.y == 0, 0] -= 3.0

    res = ray.embedding_map(method="tsne", embeddings=emb, outlier_quantile=0.05)
    assert res.chart_spec() is not None
    assert res.metrics["embedding_backend"] == "precomputed"
    assert res.metrics["knn_purity"] > 0.90

    class DummyEncoder:
        def encode(self, texts: list[str], show_progress_bar: bool = False) -> np.ndarray:
            return emb

    res_enc = ray.embedding_map(method="pca", model=DummyEncoder(), outlier_quantile=0.0)
    assert res_enc.metrics["embedding_backend"] == "DummyEncoder"
    assert res_enc.metrics["outliers_trimmed"] == 0
