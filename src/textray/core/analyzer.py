"""Stateful TextRay analyzer orchestrating all diagnostics with smart lazy caching."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from textray.core.result import DiagnosticResult
from textray.core.text_utils import merge_exclude_terms, resolve_stopwords
from textray.core.validation import ValidatedDataset, validate_inputs
from textray.diagnostics.artifacts import (
    extract_surface_features,
    run_pattern_audit,
    run_shortcut_ablation,
    run_surface_audit,
)
from textray.diagnostics.duplicates import run_duplicates
from textray.diagnostics.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    ProjectionMethod,
    run_embedding_map,
)
from textray.diagnostics.lexical import (
    DividingMetric,
    run_context,
    run_dispersion,
    run_dividing_terms,
    run_term_frequency,
    run_word_correlation,
)
from textray.diagnostics.model_errors import (
    run_error_analysis,
    run_label_issues,
    run_model_vs_baseline,
)
from textray.diagnostics.pos import PosBackend, run_pos_distribution
from textray.diagnostics.summary import run_summary
from textray.diagnostics.surrogates import run_decision_tree, run_linear_drivers
from textray.report.builder import build_html_report
from textray.visuals.theme import register_theme


class TextRay:
    """One-stop diagnostic explorer for binary text classification datasets and models.

    Prefer constructing via :func:`textray.analyze` or directly with ``TextRay(df, text_col, label_col)``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        text_col: str,
        label_col: str,
        *,
        positive_label: Any = None,
        y_pred: str | Sequence[Any] | np.ndarray | pd.Series | None = None,
        y_proba: str | Sequence[float] | np.ndarray | pd.Series | None = None,
        split_col: str | None = None,
        stopwords: str | Iterable[str] | None = "english",
        exclude_terms: Iterable[str] | None = None,
        random_state: int = 42,
    ) -> None:
        register_theme()
        self.dataset: ValidatedDataset = validate_inputs(
            df=df,
            text_col=text_col,
            label_col=label_col,
            positive_label=positive_label,
            y_pred=y_pred,
            y_proba=y_proba,
            split_col=split_col,
        )
        self.text_col = text_col
        self.label_col = label_col
        self.stopwords: frozenset[str] = resolve_stopwords(stopwords)
        self.exclude_terms: tuple[str, ...] = merge_exclude_terms(exclude_terms, None)
        self.random_state = random_state

        # Internal lazy caches
        self._surface_df: pd.DataFrame | None = None
        self._embedding_cache: dict[tuple[str, bool, tuple[str, ...]], tuple[np.ndarray, str]] = {}

    @property
    def pos_name(self) -> str:
        return self.dataset.pos_name

    @property
    def neg_name(self) -> str:
        return self.dataset.neg_name

    @property
    def has_predictions(self) -> bool:
        return self.dataset.y_pred is not None

    def __repr__(self) -> str:
        pred_flag = "yes" if self.has_predictions else "no"
        return (
            f"TextRay(n_docs={len(self.dataset.texts):,}, "
            f"positive={self.pos_name!r}, negative={self.neg_name!r}, "
            f"predictions={pred_flag})"
        )

    def _get_surface_df(self) -> pd.DataFrame:
        if self._surface_df is None:
            self._surface_df = extract_surface_features(self.dataset.texts)
        return self._surface_df

    def _effective_exclude(self, exclude_terms: Iterable[str] | None) -> tuple[str, ...]:
        return merge_exclude_terms(self.exclude_terms, exclude_terms)

    # ------------------------------------------------------------------
    # Overview & Context
    # ------------------------------------------------------------------
    def summary(self, n_bins: int = 10) -> DiagnosticResult:
        """Corpus health summary: class balance, vocabulary overlap, and row-order drift."""
        return run_summary(self.dataset, stopwords=self.stopwords, n_bins=n_bins)

    def context(self, term: str, n: int = 10, window: int = 70) -> DiagnosticResult:
        """Key-Word-In-Context (KWIC) concordance table split across Positive and Negative docs."""
        return run_context(self.dataset, term=term, n=n, window=window)

    # ------------------------------------------------------------------
    # Lexical & Yellowbrick-Inspired Visuals
    # ------------------------------------------------------------------
    def dividing_terms(
        self,
        ngrams: Sequence[int] = (1, 2, 3),
        metric: DividingMetric = "log_odds",
        top_n: int = 20,
        view: Literal["bars", "scatter", "both"] = "bars",
        exclude_terms: Iterable[str] | None = None,
        min_df: int = 2,
    ) -> DiagnosticResult:
        """Side-by-side diverging charts & statistics for unigrams, bigrams, and trigrams."""
        return run_dividing_terms(
            dataset=self.dataset,
            ngrams=ngrams,
            metric=metric,
            top_n=top_n,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
            view=view,
            min_df=min_df,
        )

    def term_frequency(
        self,
        top_n: int = 30,
        by_class: bool = True,
        compare_stopwords: bool = False,
        exclude_terms: Iterable[str] | None = None,
    ) -> DiagnosticResult:
        """Yellowbrick FreqDistVisualizer equivalent: corpus token frequency distribution."""
        return run_term_frequency(
            dataset=self.dataset,
            top_n=top_n,
            by_class=by_class,
            compare_stopwords=compare_stopwords,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
        )

    def dispersion(
        self,
        terms: Sequence[str] | None = None,
        mode: Literal["corpus", "document"] = "corpus",
        top_n_auto: int = 8,
        exclude_terms: Iterable[str] | None = None,
        max_points: int = 5000,
    ) -> DiagnosticResult:
        """Yellowbrick DispersionPlot upgraded for binary classification (corpus or within-doc)."""
        return run_dispersion(
            dataset=self.dataset,
            terms=terms,
            mode=mode,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
            top_n_auto=top_n_auto,
            max_points=max_points,
        )

    def word_correlation(
        self,
        terms: Sequence[str] | None = None,
        top_n: int = 16,
        mode: Literal["all", "diff"] = "all",
        exclude_terms: Iterable[str] | None = None,
    ) -> DiagnosticResult:
        """Yellowbrick WordCorrelationPlot: co-occurrence heatmap (overall or class-difference)."""
        return run_word_correlation(
            dataset=self.dataset,
            terms=terms,
            top_n=top_n,
            mode=mode,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
        )

    def pos_distribution(
        self,
        backend: PosBackend = "auto",
        spacy_model: str = "en_core_web_sm",
        normalize: bool = True,
        sample_n: int = 2000,
        auto_download: bool = True,
    ) -> DiagnosticResult:
        """Yellowbrick PosTagVisualizer equivalent comparing Universal POS tags across classes."""
        return run_pos_distribution(
            dataset=self.dataset,
            backend=backend,
            spacy_model=spacy_model,
            normalize=normalize,
            sample_n=sample_n,
            auto_download=auto_download,
            random_state=self.random_state,
        )

    # ------------------------------------------------------------------
    # Artifact, Leakage & Duplicate Audits
    # ------------------------------------------------------------------
    def surface_audit(self, sample_n: int = 3000) -> DiagnosticResult:
        """Non-semantic structural feature audit + metadata-only canary classifier."""
        return run_surface_audit(
            dataset=self.dataset,
            surface_df=self._get_surface_df(),
            random_state=self.random_state,
            sample_n=sample_n,
        )

    def pattern_audit(self, boundary_tokens: int = 5) -> DiagnosticResult:
        """Regex artifact scanner (dates, numbers, IDs) + header/footer boundary check."""
        return run_pattern_audit(
            dataset=self.dataset,
            boundary_tokens=boundary_tokens,
            stopwords=self.stopwords,
        )

    def shortcut_ablation(
        self,
        exclude_terms: Iterable[str] | None = None,
        top_k_terms: int = 10,
        boundary_tokens: int = 5,
    ) -> DiagnosticResult:
        """Measure CV ROC-AUC drop when masking dates, digits, boundaries, or top-K terms."""
        return run_shortcut_ablation(
            dataset=self.dataset,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
            top_k_terms=top_k_terms,
            boundary_tokens=boundary_tokens,
            surface_df=self._get_surface_df(),
            random_state=self.random_state,
        )

    def duplicates(self, near_threshold: float = 0.95, max_pairs: int = 2000) -> DiagnosticResult:
        """Detect exact/near duplicates, opposite-label conflicts, and cross-split leakage."""
        return run_duplicates(
            dataset=self.dataset,
            near_threshold=near_threshold,
            max_pairs=max_pairs,
        )

    # ------------------------------------------------------------------
    # Interpretable Surrogates
    # ------------------------------------------------------------------
    def decision_tree(
        self,
        max_depth: int = 3,
        representation: Literal["tfidf", "count"] = "tfidf",
        ngram_range: tuple[int, int] = (1, 2),
        exclude_terms: Iterable[str] | None = None,
        min_samples_leaf: int = 5,
    ) -> DiagnosticResult:
        """Fit a shallow decision tree and render a clean interactive Altair tree diagram."""
        return run_decision_tree(
            dataset=self.dataset,
            max_depth=max_depth,
            representation=representation,
            ngram_range=ngram_range,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
            min_samples_leaf=min_samples_leaf,
            random_state=self.random_state,
        )

    def linear_drivers(
        self,
        top_n: int = 20,
        penalty: Literal["l1", "l2"] = "l2",
        ngram_range: tuple[int, int] = (1, 2),
        C: float = 1.0,
        exclude_terms: Iterable[str] | None = None,
    ) -> DiagnosticResult:
        """Fit a sparse regularized linear surrogate to expose top positive/negative term drivers."""
        return run_linear_drivers(
            dataset=self.dataset,
            top_n=top_n,
            penalty=penalty,
            ngram_range=ngram_range,
            C=C,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
            random_state=self.random_state,
        )

    # ------------------------------------------------------------------
    # Semantic Embeddings (Yellowbrick UMAP + t-SNE + Outlier Trimming)
    # ------------------------------------------------------------------
    def embedding_map(
        self,
        method: ProjectionMethod = "umap",
        model: str | Any = DEFAULT_EMBEDDING_MODEL,
        embeddings: np.ndarray | None = None,
        normalize: bool = True,
        outlier_quantile: float = 0.05,
        metric: Literal["cosine", "euclidean"] = "cosine",
        sample_n: int = 5000,
        show_density: bool = False,
        exclude_terms: Iterable[str] | None = None,
    ) -> DiagnosticResult:
        """Interactive 2D UMAP/t-SNE/PCA semantic map with outlier trimming and class isolation."""
        eff_exclude = self._effective_exclude(exclude_terms)
        cache_key = (
            model if isinstance(model, str) else f"obj:{id(model)}",
            normalize,
            eff_exclude,
        )
        cached = self._embedding_cache.get(cache_key) if embeddings is None else None

        result, computed = run_embedding_map(
            dataset=self.dataset,
            method=method,
            model=model,
            embeddings=embeddings,
            normalize=normalize,
            outlier_quantile=outlier_quantile,
            metric=metric,
            sample_n=sample_n,
            show_density=show_density,
            stopwords=self.stopwords,
            exclude_terms=eff_exclude,
            cached_embeddings=cached,
            random_state=self.random_state,
        )
        if embeddings is None:
            self._embedding_cache[cache_key] = computed
        return result

    # ------------------------------------------------------------------
    # Model & Error Diagnostics
    # ------------------------------------------------------------------
    def error_analysis(
        self,
        top_n: int = 15,
        exclude_terms: Iterable[str] | None = None,
    ) -> DiagnosticResult:
        """Slice TP/FP/TN/FN outcomes and find n-grams driving False Positives & False Negatives."""
        return run_error_analysis(
            dataset=self.dataset,
            top_n=top_n,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
        )

    def label_issues(self, top_n: int = 25) -> DiagnosticResult:
        """Surface highest-confidence label disagreements (works with or without y_proba)."""
        return run_label_issues(
            dataset=self.dataset,
            top_n=top_n,
            stopwords=self.stopwords,
            random_state=self.random_state,
        )

    def model_vs_baseline(self) -> DiagnosticResult:
        """Benchmark user predictions against metadata canary, BoW, and TF-IDF baselines."""
        return run_model_vs_baseline(
            dataset=self.dataset,
            stopwords=self.stopwords,
            surface_df=self._get_surface_df(),
            random_state=self.random_state,
        )

    # ------------------------------------------------------------------
    # Full HTML Diagnostic Report
    # ------------------------------------------------------------------
    def report(
        self,
        path: str | Path | None = None,
        *,
        title: str | None = None,
        include_embeddings: bool = True,
        include_pos: bool = True,
        embedding_method: ProjectionMethod = "umap",
        embedding_model: str | Any = DEFAULT_EMBEDDING_MODEL,
        outlier_quantile: float = 0.05,
    ) -> str:
        """Run the full diagnostic suite and generate a self-contained interactive HTML report."""
        results: list[DiagnosticResult] = [
            self.summary(),
            self.dividing_terms(ngrams=(1, 2, 3), view="both"),
            self.surface_audit(),
            self.pattern_audit(),
            self.shortcut_ablation(),
            self.duplicates(),
            self.decision_tree(),
            self.linear_drivers(),
            self.term_frequency(compare_stopwords=True),
            self.dispersion(mode="document"),
            self.word_correlation(mode="all"),
            self.label_issues(),
        ]

        if include_pos:
            results.append(self.pos_distribution())

        if include_embeddings:
            results.append(
                self.embedding_map(
                    method=embedding_method,
                    model=embedding_model,
                    outlier_quantile=outlier_quantile,
                )
            )

        if self.has_predictions:
            results.append(self.error_analysis())
            results.append(self.model_vs_baseline())

        report_title = (
            title or f"Binary Text Classification Audit: {self.pos_name} vs {self.neg_name}"
        )
        return build_html_report(
            results=results,
            title=report_title,
            pos_name=self.pos_name,
            neg_name=self.neg_name,
            n_docs=len(self.dataset.texts),
            output_path=path,
        )


def analyze(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    *,
    positive_label: Any = None,
    y_pred: str | Sequence[Any] | np.ndarray | pd.Series | None = None,
    y_proba: str | Sequence[float] | np.ndarray | pd.Series | None = None,
    split_col: str | None = None,
    stopwords: str | Iterable[str] | None = "english",
    exclude_terms: Iterable[str] | None = None,
    random_state: int = 42,
) -> TextRay:
    """Create a :class:`TextRay` diagnostic analyzer for a binary text classification DataFrame."""
    return TextRay(
        df=df,
        text_col=text_col,
        label_col=label_col,
        positive_label=positive_label,
        y_pred=y_pred,
        y_proba=y_proba,
        split_col=split_col,
        stopwords=stopwords,
        exclude_terms=exclude_terms,
        random_state=random_state,
    )
