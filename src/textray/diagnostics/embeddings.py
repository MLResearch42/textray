"""Semantic embedding computation, UMAP/t-SNE/PCA projection, outlier trimming, and separability metrics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize as l2_normalize

from textray.core.result import DiagnosticResult, DiagnosticWarning
from textray.core.text_utils import mask_terms_series, truncate_snippet
from textray.core.validation import ValidatedDataset
from textray.visuals.embedding_charts import build_embedding_map_chart

ProjectionMethod = Literal["umap", "tsne", "pca"]
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def compute_document_embeddings(
    texts: pd.Series,
    model: str | Any = DEFAULT_EMBEDDING_MODEL,
    embeddings: np.ndarray | None = None,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    normalize: bool = True,
    random_state: int = 42,
) -> tuple[np.ndarray, str, list[DiagnosticWarning]]:
    """Resolve document embeddings via precomputed array, SentenceTransformer, or TF-IDF+SVD fallback."""
    warnings: list[DiagnosticWarning] = []
    cleaned = mask_terms_series(texts, exclude_terms)

    if embeddings is not None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise ValueError(f"embeddings must have shape ({len(texts)}, D), got {arr.shape}.")
        if normalize:
            arr = l2_normalize(arr, norm="l2")
        return arr, "precomputed", warnings

    # User passed an already-instantiated SentenceTransformer (or duck-typed encoder with .encode)
    if not isinstance(model, str) and hasattr(model, "encode"):
        encoded = np.asarray(
            model.encode(cleaned.tolist(), show_progress_bar=False), dtype=np.float32
        )
        if normalize:
            encoded = l2_normalize(encoded, norm="l2")
        return encoded, type(model).__name__, warnings

    if not isinstance(model, str):
        raise TypeError(
            "model must be a sentence-transformers model name string, 'tfidf-svd', "
            "or an object exposing .encode(texts)."
        )

    if model.lower() == "tfidf-svd":
        arr = _tfidf_svd_embeddings(cleaned, stopwords=stopwords, random_state=random_state)
        if normalize:
            arr = l2_normalize(arr, norm="l2")
        return arr, "tfidf-svd", warnings

    # Attempt SentenceTransformer encoding
    try:
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer(model)
        encoded = np.asarray(
            st_model.encode(
                cleaned.tolist(), show_progress_bar=False, normalize_embeddings=normalize
            ),
            dtype=np.float32,
        )
        return encoded, model, warnings
    except ImportError as exc:
        if model != DEFAULT_EMBEDDING_MODEL:
            raise ImportError(
                f"Requested embedding model '{model}' requires `sentence-transformers`. "
                "Install it with: `pip install textray[embeddings]`"
            ) from exc
        arr = _tfidf_svd_embeddings(cleaned, stopwords=stopwords, random_state=random_state)
        if normalize:
            arr = l2_normalize(arr, norm="l2")
        warnings.append(
            DiagnosticWarning(
                severity="info",
                category="Embedding Fallback",
                message=(
                    "`sentence-transformers` is not installed; used TF-IDF + TruncatedSVD embeddings. "
                    "Install `pip install textray[embeddings]` to use neural Sentence-Transformer models."
                ),
            )
        )
        return arr, "tfidf-svd (fallback)", warnings
    except Exception as exc:
        if model != DEFAULT_EMBEDDING_MODEL:
            raise RuntimeError(
                f"Failed to load Sentence-Transformer model '{model}': {exc}"
            ) from exc
        arr = _tfidf_svd_embeddings(cleaned, stopwords=stopwords, random_state=random_state)
        if normalize:
            arr = l2_normalize(arr, norm="l2")
        warnings.append(
            DiagnosticWarning(
                severity="info",
                category="Embedding Fallback",
                message=(
                    f"Could not load '{model}' ({exc}); fell back to TF-IDF + TruncatedSVD embeddings."
                ),
            )
        )
        return arr, "tfidf-svd (fallback)", warnings


def _tfidf_svd_embeddings(
    texts: pd.Series,
    stopwords: frozenset[str],
    n_components: int = 64,
    random_state: int = 42,
) -> np.ndarray:
    stop_list = sorted(stopwords) if stopwords else None
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words=stop_list,
        min_df=2 if len(texts) >= 15 else 1,
        max_features=12000,
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    max_rank = max(2, min(n_components, X.shape[0] - 1, X.shape[1] - 1))
    if X.shape[1] <= 2 or X.shape[0] <= 3:
        dense = X.toarray().astype(np.float32)
        if dense.shape[1] < 2:
            dense = np.pad(dense, ((0, 0), (0, 2 - dense.shape[1])))
        return dense
    svd = TruncatedSVD(n_components=max_rank, random_state=random_state)
    return svd.fit_transform(X).astype(np.float32)


def _project_2d(
    X: np.ndarray,
    method: ProjectionMethod,
    metric: str,
    random_state: int,
) -> tuple[np.ndarray, str, list[DiagnosticWarning]]:
    warnings: list[DiagnosticWarning] = []
    n_samples = X.shape[0]
    if n_samples < 4:
        pca = PCA(n_components=2, random_state=random_state)
        coords = pca.fit_transform(X) if X.shape[1] >= 2 else np.zeros((n_samples, 2))
        return coords, "pca", warnings

    if method == "umap":
        try:
            import umap

            n_neighbors = min(15, max(3, n_samples // 10))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric=metric,
                random_state=random_state,
            )
            return np.asarray(reducer.fit_transform(X), dtype=float), "umap", warnings
        except ImportError:
            warnings.append(
                DiagnosticWarning(
                    severity="info",
                    category="Projection Fallback",
                    message=(
                        "`umap-learn` is not installed; fell back to t-SNE projection. "
                        "Install `pip install textray[embeddings]` for UMAP."
                    ),
                )
            )
            method = "tsne"

    if method == "tsne":
        perplexity = float(min(30, max(5, (n_samples - 1) // 3)))
        # Pre-reduce if high dimensional for speed & stability
        X_in = X
        if X.shape[1] > 50 and n_samples > 50:
            X_in = PCA(n_components=50, random_state=random_state).fit_transform(X)
        tsne_metric = "cosine" if metric == "cosine" else "euclidean"
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            metric=tsne_metric,
            init="pca" if tsne_metric == "euclidean" else "random",
            learning_rate="auto",
            random_state=random_state,
        )
        return np.asarray(tsne.fit_transform(X_in), dtype=float), "tsne", warnings

    if method == "pca":
        pca = PCA(n_components=2, random_state=random_state)
        return np.asarray(pca.fit_transform(X), dtype=float), "pca", warnings

    raise ValueError(f"Unsupported projection method '{method}'. Use 'umap', 'tsne', or 'pca'.")


def run_embedding_map(
    dataset: ValidatedDataset,
    method: ProjectionMethod = "umap",
    model: str | Any = DEFAULT_EMBEDDING_MODEL,
    embeddings: np.ndarray | None = None,
    normalize: bool = True,
    outlier_quantile: float = 0.05,
    metric: Literal["cosine", "euclidean"] = "cosine",
    sample_n: int = 5000,
    show_density: bool = False,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    cached_embeddings: tuple[np.ndarray, str] | None = None,
    random_state: int = 42,
) -> tuple[DiagnosticResult, tuple[np.ndarray, str]]:
    """Embed documents, project to 2D, trim outliers, compute k-NN purity, and build Altair map."""
    if not (0.0 <= outlier_quantile < 0.5):
        raise ValueError("outlier_quantile must be in [0.0, 0.5).")

    warnings: list[DiagnosticWarning] = []
    if cached_embeddings is not None and embeddings is None:
        X_full, backend_label = cached_embeddings
    else:
        X_full, backend_label, emb_warnings = compute_document_embeddings(
            texts=dataset.texts,
            model=model,
            embeddings=embeddings,
            stopwords=stopwords,
            exclude_terms=exclude_terms,
            normalize=normalize,
            random_state=random_state,
        )
        warnings.extend(emb_warnings)

    n_total = len(dataset.texts)
    if n_total > sample_n:
        rng = np.random.default_rng(random_state)
        pos_idx = np.where(dataset.y == 1)[0]
        neg_idx = np.where(dataset.y == 0)[0]
        pos_take = int(round(sample_n * len(pos_idx) / n_total))
        neg_take = sample_n - pos_take
        sel = np.sort(
            np.concatenate(
                [
                    rng.choice(pos_idx, size=min(len(pos_idx), max(2, pos_take)), replace=False),
                    rng.choice(neg_idx, size=min(len(neg_idx), max(2, neg_take)), replace=False),
                ]
            )
        )
    else:
        sel = np.arange(n_total)

    X_sub = X_full[sel]
    y_sub = dataset.y[sel]

    # Quantitative separability in high-dimensional embedding space
    k = min(10, max(2, len(sel) - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric)
    nn.fit(X_sub)
    _, indices = nn.kneighbors(X_sub)
    neighbor_labels = y_sub[indices[:, 1:]]  # exclude self
    same_class_frac = (neighbor_labels == y_sub[:, None]).mean(axis=1)
    knn_purity = float(same_class_frac.mean())
    confused_zone_pct = float((same_class_frac < 0.6).mean() * 100.0)

    try:
        sil_score = (
            float(silhouette_score(X_sub, y_sub, metric=metric))
            if len(np.unique(y_sub)) == 2
            else 0.0
        )
    except Exception:
        sil_score = 0.0

    # 2D projection
    coords, used_method, proj_warnings = _project_2d(
        X_sub, method=method, metric=metric, random_state=random_state
    )
    warnings.extend(proj_warnings)

    # Outlier trimming by distance from 2D coordinate median (robust to extreme points)
    center = np.median(coords, axis=0)
    dist_2d = np.linalg.norm(coords - center, axis=1)
    if outlier_quantile > 0.0 and len(coords) >= 20:
        cutoff = float(np.quantile(dist_2d, 1.0 - outlier_quantile))
        is_outlier = dist_2d > cutoff
    else:
        is_outlier = np.zeros(len(coords), dtype=bool)

    word_counts = np.array([len(str(t).split()) for t in dataset.texts.iloc[sel]], dtype=int)
    snippets = [truncate_snippet(str(t), 160) for t in dataset.texts.iloc[sel]]

    emb_df = pd.DataFrame(
        {
            "doc_index": sel,
            "x": np.round(coords[:, 0], 4),
            "y": np.round(coords[:, 1], 4),
            "class_label": dataset.class_labels.iloc[sel].to_numpy(),
            "local_purity": np.round(same_class_frac, 3),
            "dist_from_center": np.round(dist_2d, 4),
            "is_outlier": is_outlier,
            "word_count": word_counts,
            "snippet": snippets,
        }
    )

    if dataset.y_pred is not None:
        pred_sub = dataset.y_pred[sel]
        emb_df["outcome"] = np.where(
            (y_sub == 1) & (pred_sub == 1),
            "TP",
            np.where(
                (y_sub == 0) & (pred_sub == 0),
                "TN",
                np.where((y_sub == 0) & (pred_sub == 1), "FP", "FN"),
            ),
        )
    if dataset.y_proba is not None:
        emb_df["y_proba"] = np.round(dataset.y_proba[sel], 4)

    plot_df = emb_df[~emb_df["is_outlier"]].reset_index(drop=True)
    outliers_df = (
        emb_df[emb_df["is_outlier"]]
        .sort_values("dist_from_center", ascending=False)
        .reset_index(drop=True)
    )

    if knn_purity < 0.62:
        warnings.append(
            DiagnosticWarning(
                severity="warning",
                category="High Semantic Class Overlap",
                message=(
                    f"10-NN class purity in embedding space is low ({knn_purity:.2f}; "
                    f"{confused_zone_pct:.1f}% of docs sit in mixed-class neighborhoods)."
                ),
                evidence={
                    "knn_purity": round(knn_purity, 4),
                    "confused_zone_pct": round(confused_zone_pct, 2),
                },
            )
        )

    chart = build_embedding_map_chart(
        plot_df=plot_df,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        method_label=used_method.upper(),
        backend_label=backend_label,
        n_trimmed=len(outliers_df),
        show_density=show_density,
    )

    result = DiagnosticResult(
        name="embedding_map",
        title=f"Semantic Embedding Map ({used_method.upper()} • {backend_label})",
        chart=chart,
        data=emb_df,
        metrics={
            "projection": used_method,
            "embedding_backend": backend_label,
            "knn_purity": round(knn_purity, 4),
            "silhouette_score": round(sil_score, 4),
            "confused_zone_pct": round(confused_zone_pct, 2),
            "outliers_trimmed": len(outliers_df),
        },
        warnings=warnings,
        extras={"outliers": outliers_df},
        description=(
            f"Interactive 2D {used_method.upper()} projection of {len(plot_df):,} documents "
            f"(trimmed {len(outliers_df):,} extreme outliers). Click the class legend to isolate classes."
        ),
    )
    return result, (X_full, backend_label)
