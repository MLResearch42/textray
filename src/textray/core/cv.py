"""Shared cross-validation helpers and the per-analyzer baseline cache.

Every "leak-free" score in textray (metadata canary, TF-IDF / BoW baselines, ablations,
surrogate CV AUCs) goes through :func:`oof_predict`, so they all use the same folds and the
same fallbacks. :class:`BaselineCache` lets one ``TextRay`` reuse the expensive baselines
across diagnostics, so the report shows one consistent "baseline AUC".
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from textray.core.text_utils import VECTORIZER_TOKEN_PATTERN

# One setting for every TF-IDF / BoW baseline, so all sections report the same number.
BASELINE_MAX_FEATURES = 10000
BASELINE_NGRAM_RANGE: tuple[int, int] = (1, 2)


def can_cross_validate(y: np.ndarray) -> bool:
    """True when there are enough documents of each class for stratified CV."""
    return len(y) >= 4 and int(min((y == 1).sum(), (y == 0).sum())) >= 2


def n_cv_splits(y: np.ndarray, max_splits: int = 5) -> int:
    min_class = int(min((y == 1).sum(), (y == 0).sum()))
    return max(2, min(max_splits, min_class))


def oof_predict(
    y: np.ndarray,
    fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
    random_state: int = 42,
) -> np.ndarray:
    """Out-of-fold P(positive) using stratified K-fold.

    ``fit_predict(train_idx, valid_idx)`` must fit on the train rows and return probabilities
    for the validation rows. A fold that raises ``ValueError`` (e.g. empty vocabulary) scores
    0.5. Returns all-0.5 when there is too little data to cross-validate.
    """
    if not can_cross_validate(y):
        return np.full(len(y), 0.5)
    cv = StratifiedKFold(n_splits=n_cv_splits(y), shuffle=True, random_state=random_state)
    oof = np.full(len(y), 0.5, dtype=float)
    for tr, va in cv.split(np.zeros(len(y)), y):
        try:
            oof[va] = fit_predict(tr, va)
        except ValueError:
            oof[va] = 0.5
    return oof


def make_text_vectorizer(
    n_train_docs: int,
    stopwords: frozenset[str],
    ngram_range: tuple[int, int] = BASELINE_NGRAM_RANGE,
    use_tfidf: bool = True,
    max_features: int = BASELINE_MAX_FEATURES,
) -> TfidfVectorizer | CountVectorizer:
    kwargs: dict[str, Any] = {
        "ngram_range": ngram_range,
        "stop_words": sorted(stopwords) if stopwords else None,
        "min_df": 2 if n_train_docs >= 15 else 1,
        "max_features": max_features,
        "token_pattern": VECTORIZER_TOKEN_PATTERN,
    }
    return TfidfVectorizer(**kwargs) if use_tfidf else CountVectorizer(**kwargs)


def oof_text_baseline(
    texts: pd.Series,
    y: np.ndarray,
    stopwords: frozenset[str],
    *,
    ngram_range: tuple[int, int] = BASELINE_NGRAM_RANGE,
    use_tfidf: bool = True,
    mask_top_k_in_fold: int = 0,
    random_state: int = 42,
) -> np.ndarray:
    """Out-of-fold probabilities from a TF-IDF (or BoW) + LogisticRegression baseline.

    ``mask_top_k_in_fold`` drops the K strongest terms of each training fold before the final
    fit, which measures how much the baseline depends on a handful of keywords.
    """
    arr = texts.to_numpy()

    def _fit_predict(tr: np.ndarray, va: np.ndarray) -> np.ndarray:
        vec = make_text_vectorizer(len(tr), stopwords, ngram_range, use_tfidf)
        X_tr = vec.fit_transform(arr[tr])
        X_va = vec.transform(arr[va])
        if mask_top_k_in_fold > 0 and X_tr.shape[1] > mask_top_k_in_fold:
            probe = LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)
            probe.fit(X_tr, y[tr])
            top_idx = np.argsort(np.abs(probe.coef_[0]))[::-1][:mask_top_k_in_fold]
            keep = np.ones(X_tr.shape[1], dtype=bool)
            keep[top_idx] = False
            X_tr, X_va = X_tr[:, keep], X_va[:, keep]
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)
        clf.fit(X_tr, y[tr])
        return clf.predict_proba(X_va)[:, 1]

    return oof_predict(y, _fit_predict, random_state=random_state)


@dataclass(frozen=True)
class CanaryResult:
    """Metadata-only canary: out-of-fold probabilities, ROC-AUC and mean coefficients."""

    oof: np.ndarray
    auc: float
    coefs: np.ndarray


def metadata_canary(
    surface_df: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
) -> CanaryResult:
    """Leak-free CV of a LogisticRegression trained only on non-semantic surface features."""
    from sklearn.metrics import roc_auc_score

    X = surface_df.to_numpy(dtype=float)
    if not can_cross_validate(y):
        return CanaryResult(np.full(len(y), 0.5), 0.5, np.zeros(X.shape[1]))

    n_splits = n_cv_splits(y)
    coefs = np.zeros(X.shape[1], dtype=float)

    def _fit_predict(tr: np.ndarray, va: np.ndarray) -> np.ndarray:
        nonlocal coefs
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)),
            ]
        )
        pipe.fit(X[tr], y[tr])
        coefs = coefs + pipe.named_steps["clf"].coef_[0] / n_splits
        return pipe.predict_proba(X[va])[:, 1]

    oof = oof_predict(y, _fit_predict, random_state=random_state)
    return CanaryResult(oof=oof, auc=float(roc_auc_score(y, oof)), coefs=coefs)


class BaselineCache:
    """Memoises expensive, deterministic baseline computations for one ``TextRay``.

    Keys must capture every input that changes the result (stopwords, random_state, ...).
    """

    def __init__(self) -> None:
        self._store: dict[Hashable, Any] = {}

    def get_or_compute(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        if key not in self._store:
            self._store[key] = compute()
        return self._store[key]

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


def cached_text_baseline(
    cache: BaselineCache | None,
    texts: pd.Series,
    y: np.ndarray,
    stopwords: frozenset[str],
    *,
    use_tfidf: bool = True,
    ngram_range: tuple[int, int] = BASELINE_NGRAM_RANGE,
    random_state: int = 42,
) -> np.ndarray:
    """OOF baseline on the analyzer's full corpus, reused across diagnostics when cached."""

    def _compute() -> np.ndarray:
        return oof_text_baseline(
            texts,
            y,
            stopwords,
            ngram_range=ngram_range,
            use_tfidf=use_tfidf,
            random_state=random_state,
        )

    if cache is None:
        return _compute()
    key = ("text_baseline", use_tfidf, ngram_range, stopwords, random_state)
    return cache.get_or_compute(key, _compute)


def cached_metadata_canary(
    cache: BaselineCache | None,
    surface_df: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
) -> CanaryResult:
    if cache is None:
        return metadata_canary(surface_df, y, random_state=random_state)
    return cache.get_or_compute(
        ("metadata_canary", random_state),
        lambda: metadata_canary(surface_df, y, random_state=random_state),
    )
