"""Stateful TextRay analyzer orchestrating all diagnostics with smart lazy caching."""

from __future__ import annotations

import sys
import time
import traceback
import warnings
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from textray.core.cv import BaselineCache
from textray.core.result import DiagnosticResult, DiagnosticWarning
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
    embedding_sample_size,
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
        """
        Parameters
        ----------
        stopwords:
            ``"english"`` (default, scikit-learn's 318 words), ``"short"`` (~40 function
            words; keeps negations and pronouns), ``"long"`` (``"english"`` plus contractions
            and conversational filler), ``None`` for no removal, or your own list of words.
        """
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
        self._embedding_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, str]] = {}
        # Shared CV baselines (TF-IDF, BoW, metadata canary) reused across diagnostics
        self._baselines = BaselineCache()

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
        stopwords: str | Iterable[str] | None = "default",
    ) -> DiagnosticResult:
        """Side-by-side diverging charts & statistics for unigrams, bigrams, and trigrams.

        ``stopwords`` overrides the analyzer's list for this call only: ``"short"``,
        ``"english"``, ``"long"``, ``None`` or a custom list. ``"default"`` keeps the
        analyzer's setting.
        """
        call_stopwords = (
            self.stopwords
            if isinstance(stopwords, str) and stopwords == "default"
            else resolve_stopwords(stopwords)
        )
        return run_dividing_terms(
            dataset=self.dataset,
            ngrams=ngrams,
            metric=metric,
            top_n=top_n,
            stopwords=call_stopwords,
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
            cache=self._baselines,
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
            cache=self._baselines,
        )

    def duplicates(
        self,
        near_threshold: float = 0.95,
        max_pairs: int = 2000,
        flag_conflicts: bool = True,
    ) -> DiagnosticResult:
        """Detect exact/near duplicates, opposite-label conflicts, and cross-split leakage.

        Counts cover every pair; ``max_pairs`` only limits the rows listed in ``.data``.
        ``flag_conflicts=True`` raises a critical warning for contradictory pairs (same text,
        opposite labels) and lists every document involved in ``.extras["conflicting_docs"]``.
        """
        return run_duplicates(
            dataset=self.dataset,
            near_threshold=near_threshold,
            max_pairs=max_pairs,
            flag_conflicts=flag_conflicts,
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
        outlier_quantile: float = 0.0,
        metric: Literal["cosine", "euclidean"] = "cosine",
        sample_n: int = 5000,
        show_density: bool = False,
        exclude_terms: Iterable[str] | None = None,
        percent_rows_embed: float | None = None,
    ) -> DiagnosticResult:
        """Interactive 2D UMAP/t-SNE/PCA semantic map with class isolation.

        Only a class-stratified sample is embedded: ``percent_rows_embed`` percent of rows
        (0-100] when given, otherwise up to ``sample_n`` rows. The default ``model`` is
        ``"tfidf-svd"``, which needs no download; pass a sentence-transformers model name or
        local path for neural embeddings. ``outlier_quantile`` > 0 hides the furthest points.
        """
        eff_exclude = self._effective_exclude(exclude_terms)
        n_embed = embedding_sample_size(len(self.dataset.texts), sample_n, percent_rows_embed)
        model_key = str(model) if isinstance(model, (str, Path)) else f"obj:{id(model)}"
        cache_key = (
            model_key,
            normalize,
            eff_exclude,
            n_embed,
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
            percent_rows_embed=percent_rows_embed,
        )
        if embeddings is None and computed[1].shape[0] > 0:
            self._embedding_cache[cache_key] = computed
        return result

    # ------------------------------------------------------------------
    # Model & Error Diagnostics
    # ------------------------------------------------------------------
    def error_analysis(
        self,
        top_n: int = 15,
        exclude_terms: Iterable[str] | None = None,
        eval_splits: Sequence[str] | None = None,
    ) -> DiagnosticResult:
        """Slice TP/FP/TN/FN outcomes and find n-grams driving False Positives & False Negatives.

        With ``split_col``, only non-training rows are scored unless ``eval_splits`` names
        the splits to use (e.g. ``["test"]``).
        """
        return run_error_analysis(
            dataset=self.dataset,
            top_n=top_n,
            stopwords=self.stopwords,
            exclude_terms=self._effective_exclude(exclude_terms),
            eval_splits=eval_splits,
        )

    def label_issues(self, top_n: int = 25) -> DiagnosticResult:
        """Surface highest-confidence label disagreements (works with or without y_proba)."""
        return run_label_issues(
            dataset=self.dataset,
            top_n=top_n,
            stopwords=self.stopwords,
            random_state=self.random_state,
            cache=self._baselines,
        )

    def model_vs_baseline(self, eval_splits: Sequence[str] | None = None) -> DiagnosticResult:
        """Benchmark user predictions against metadata canary, BoW, and TF-IDF baselines.

        With ``split_col``, every model is scored on non-training rows only, unless
        ``eval_splits`` names the splits to use (e.g. ``["test"]``).
        """
        return run_model_vs_baseline(
            dataset=self.dataset,
            stopwords=self.stopwords,
            surface_df=self._get_surface_df(),
            random_state=self.random_state,
            cache=self._baselines,
            eval_splits=eval_splits,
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
        outlier_quantile: float = 0.0,
        percent_rows_embed: float | None = None,
        inline_js: bool = True,
        progress: bool = True,
    ) -> str:
        """Run the full diagnostic suite and generate a self-contained interactive HTML report.

        A section that raises is shown as an error card instead of stopping the report.
        ``progress=True`` prints one line per section with its run time. ``inline_js=True``
        embeds the chart JavaScript so the file works offline; ``False`` loads it from a CDN
        (smaller file, needs internet to view).
        """
        steps: list[tuple[str, str, Callable[[], DiagnosticResult]]] = [
            ("summary", "Corpus Summary", self.summary),
            (
                "dividing_terms",
                "Class-Dividing Terms",
                lambda: self.dividing_terms(ngrams=(1, 2, 3), view="both"),
            ),
            ("surface_audit", "Surface & Metadata Leakage Audit", self.surface_audit),
            ("pattern_audit", "Pattern & Positional Boundary Audit", self.pattern_audit),
            ("shortcut_ablation", "Shortcut Sensitivity Ablation", self.shortcut_ablation),
            ("duplicates", "Duplicate & Leakage Audit", self.duplicates),
            ("decision_tree", "Decision Tree Surrogate", self.decision_tree),
            ("linear_drivers", "Linear Feature Drivers", self.linear_drivers),
            (
                "term_frequency",
                "Token Frequency Distribution",
                lambda: self.term_frequency(compare_stopwords=True),
            ),
            ("dispersion", "Lexical Dispersion", lambda: self.dispersion(mode="document")),
            (
                "word_correlation",
                "Word Co-Occurrence Correlation",
                lambda: self.word_correlation(mode="all"),
            ),
            ("label_issues", "Suspected Label Noise", self.label_issues),
        ]
        if include_pos:
            steps.append(("pos_distribution", "Part-of-Speech Distribution", self.pos_distribution))
        if include_embeddings:
            steps.append(
                (
                    "embedding_map",
                    "Semantic Embedding Map",
                    lambda: self.embedding_map(
                        method=embedding_method,
                        model=embedding_model,
                        outlier_quantile=outlier_quantile,
                        percent_rows_embed=percent_rows_embed,
                    ),
                )
            )
        if self.has_predictions:
            steps.append(("error_analysis", "Model Error Analysis", self.error_analysis))
            steps.append(("model_vs_baseline", "Model vs. Baselines", self.model_vs_baseline))

        results: list[DiagnosticResult] = []
        n_steps = len(steps)
        report_start = time.perf_counter()
        for i, (name, label, run) in enumerate(steps, start=1):
            if progress:
                print(
                    f"[textray {i:>2}/{n_steps}] {label} ...", end="", file=sys.stderr, flush=True
                )
            started = time.perf_counter()
            try:
                result = run()
                status = f"done in {time.perf_counter() - started:.1f}s"
            except Exception as exc:  # one broken section must not lose the whole report
                result = _failed_section_result(name, label, exc)
                status = f"FAILED ({type(exc).__name__}: {exc})"
            if progress:
                print(f" {status}", file=sys.stderr, flush=True)
            if result.error is not None:
                warnings.warn(
                    f"textray report: section '{name}' failed and is shown as an error card: "
                    f"{result.error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            results.append(result)

        report_title = (
            title or f"Binary Text Classification Audit: {self.pos_name} vs {self.neg_name}"
        )
        html_out = build_html_report(
            results=results,
            title=report_title,
            pos_name=self.pos_name,
            neg_name=self.neg_name,
            n_docs=len(self.dataset.texts),
            output_path=path,
            inline_js=inline_js,
        )
        if progress:
            where = f" -> {path}" if path is not None else ""
            print(
                f"[textray] report built in {time.perf_counter() - report_start:.1f}s{where}",
                file=sys.stderr,
                flush=True,
            )
        return html_out


def _failed_section_result(name: str, label: str, exc: BaseException) -> DiagnosticResult:
    """Placeholder result rendered as an error card when a report section raises."""
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-3:])
    return DiagnosticResult(
        name=name,
        title=f"{label} (failed)",
        chart=None,
        data=pd.DataFrame(),
        metrics={},
        warnings=[
            DiagnosticWarning(
                severity="warning",
                category="Section Failed",
                message=(
                    f"This check could not run: {type(exc).__name__}: {exc}. "
                    "The rest of the report is unaffected."
                ),
                evidence={"error_type": type(exc).__name__, "traceback": tb},
            )
        ],
        description="",
        error=f"{type(exc).__name__}: {exc}",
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
