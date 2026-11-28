"""Model error slicing, suspected label noise detection, and interpretable baseline benchmarking."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from textray.core.result import DiagnosticResult, DiagnosticWarning, Severity
from textray.core.text_utils import truncate_snippet
from textray.core.validation import ValidatedDataset
from textray.diagnostics.artifacts import (
    _safe_cv_splits,
    compute_metadata_canary_auc,
    extract_surface_features,
)
from textray.diagnostics.lexical import compute_dividing_terms_table
from textray.visuals.error_charts import (
    build_error_analysis_chart,
    build_label_issues_chart,
    build_model_vs_baseline_chart,
)


def _require_predictions(dataset: ValidatedDataset, method_name: str) -> np.ndarray:
    if dataset.y_pred is None:
        raise ValueError(
            f"{method_name}() requires model predictions. Pass `y_pred=` and/or `y_proba=` "
            "to `textray.analyze(...)`."
        )
    return dataset.y_pred


def run_error_analysis(
    dataset: ValidatedDataset,
    top_n: int = 15,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
) -> DiagnosticResult:
    """Slice predictions into TP/FP/TN/FN and surface terms driving False Positives & False Negatives."""
    y = dataset.y
    y_pred = _require_predictions(dataset, "error_analysis")
    y_proba = dataset.y_proba

    tp_mask = (y == 1) & (y_pred == 1)
    fp_mask = (y == 0) & (y_pred == 1)
    tn_mask = (y == 0) & (y_pred == 0)
    fn_mask = (y == 1) & (y_pred == 0)

    n_tp, n_fp, n_tn, n_fn = (
        int(tp_mask.sum()),
        int(fp_mask.sum()),
        int(tn_mask.sum()),
        int(fn_mask.sum()),
    )
    acc = float(accuracy_score(y, y_pred))
    prec = float(precision_score(y, y_pred, zero_division=0))
    rec = float(recall_score(y, y_pred, zero_division=0))
    f1 = float(f1_score(y, y_pred, zero_division=0))
    auc = float(roc_auc_score(y, y_proba)) if y_proba is not None else None

    confusion_df = pd.DataFrame(
        [
            {"outcome": "TP", "description": f"Correct {dataset.pos_name}", "count": n_tp},
            {"outcome": "TN", "description": f"Correct {dataset.neg_name}", "count": n_tn},
            {"outcome": "FP", "description": f"False {dataset.pos_name}", "count": n_fp},
            {"outcome": "FN", "description": f"Missed {dataset.pos_name}", "count": n_fn},
        ]
    )

    # Error-slice dividing terms: FP vs TN (what triggers false alarms?)
    fp_terms_df = pd.DataFrame()
    if n_fp >= 2 and n_tn >= 2:
        neg_slice = fp_mask | tn_mask
        fp_tbl = compute_dividing_terms_table(
            texts=dataset.texts.loc[neg_slice].reset_index(drop=True),
            y=fp_mask[neg_slice].astype(np.int8),
            pos_name="FP",
            neg_name="TN",
            ngram_range=(1, 2),
            metric="log_odds",
            stopwords=stopwords,
            exclude_terms=exclude_terms,
            min_df=2 if n_fp >= 4 else 1,
        )
        fp_terms_df = fp_tbl[fp_tbl["score"] > 0].head(top_n).copy()
        fp_terms_df["error_slice"] = "False Positive Drivers (FP vs TN)"

    # Error-slice dividing terms: FN vs TP (what causes misses?)
    fn_terms_df = pd.DataFrame()
    if n_fn >= 2 and n_tp >= 2:
        pos_slice = fn_mask | tp_mask
        fn_tbl = compute_dividing_terms_table(
            texts=dataset.texts.loc[pos_slice].reset_index(drop=True),
            y=fn_mask[pos_slice].astype(np.int8),
            pos_name="FN",
            neg_name="TP",
            ngram_range=(1, 2),
            metric="log_odds",
            stopwords=stopwords,
            exclude_terms=exclude_terms,
            min_df=2 if n_fn >= 4 else 1,
        )
        fn_terms_df = fn_tbl[fn_tbl["score"] > 0].head(top_n).copy()
        fn_terms_df["error_slice"] = "False Negative Drivers (FN vs TP)"

    combined_terms = pd.concat(
        [df for df in [fp_terms_df, fn_terms_df] if not df.empty], ignore_index=True
    )

    proba_df = pd.DataFrame()
    if y_proba is not None:
        outcome_arr = np.where(
            tp_mask, "TP", np.where(tn_mask, "TN", np.where(fp_mask, "FP", "FN"))
        )
        proba_df = pd.DataFrame({"outcome": outcome_arr, "y_proba": y_proba})

    warnings: list[DiagnosticWarning] = []
    if n_fp > 0 and n_fn > 0:
        ratio = max(n_fp, n_fn) / min(n_fp, n_fn)
        if ratio >= 2.5:
            dom_err = "False Positives" if n_fp > n_fn else "False Negatives"
            warnings.append(
                DiagnosticWarning(
                    severity="warning",
                    category="Asymmetric Error Profile",
                    message=(
                        f"Errors are heavily skewed toward {dom_err} ({n_fp} FP vs {n_fn} FN). "
                        "Inspect threshold calibration or class-specific artifacts."
                    ),
                    evidence={"fp": n_fp, "fn": n_fn},
                )
            )
    if not fp_terms_df.empty and float(fp_terms_df.iloc[0]["score"]) >= 2.5:
        top_fp = fp_terms_df.head(4)["term"].tolist()
        warnings.append(
            DiagnosticWarning(
                severity="info",
                category="False-Positive Trigger Terms",
                message=f"Top terms triggering False Positives: {', '.join(repr(t) for t in top_fp)}.",
                evidence={"fp_terms": top_fp},
            )
        )

    chart = build_error_analysis_chart(
        confusion_df=confusion_df,
        proba_df=proba_df,
        fp_terms_df=fp_terms_df,
        fn_terms_df=fn_terms_df,
    )

    metrics: dict[str, object] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "n_fp": n_fp,
        "n_fn": n_fn,
    }
    if auc is not None:
        metrics["roc_auc"] = round(auc, 4)

    return DiagnosticResult(
        name="error_analysis",
        title="Model Error Slice & Failure Mode Analysis",
        chart=chart,
        data=combined_terms if not combined_terms.empty else confusion_df,
        metrics=metrics,
        warnings=warnings,
        extras={"confusion": confusion_df, "fp_terms": fp_terms_df, "fn_terms": fn_terms_df},
        description=(
            "Breaks down TP/FP/TN/FN outcomes, predicted confidence, and n-grams uniquely associated "
            "with False Positives vs True Negatives and False Negatives vs True Positives."
        ),
    )


def _oof_baseline_proba(
    texts: pd.Series,
    y: np.ndarray,
    stopwords: frozenset[str],
    ngram_range: tuple[int, int] = (1, 2),
    use_tfidf: bool = True,
    random_state: int = 42,
) -> np.ndarray:
    n_docs = len(y)
    if n_docs < 4 or min((y == 1).sum(), (y == 0).sum()) < 2:
        return np.full(n_docs, 0.5)

    n_splits = _safe_cv_splits(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    stop_list = sorted(stopwords) if stopwords else None
    arr = texts.to_numpy()
    oof = np.zeros(n_docs, dtype=float)

    for tr, va in cv.split(arr, y):
        if use_tfidf:
            vec: TfidfVectorizer | CountVectorizer = TfidfVectorizer(
                ngram_range=ngram_range,
                stop_words=stop_list,
                min_df=2 if len(tr) >= 15 else 1,
                max_features=10000,
            )
        else:
            vec = CountVectorizer(
                ngram_range=ngram_range,
                stop_words=stop_list,
                min_df=2 if len(tr) >= 15 else 1,
                max_features=10000,
            )
        try:
            X_tr = vec.fit_transform(arr[tr])
            X_va = vec.transform(arr[va])
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)
            clf.fit(X_tr, y[tr])
            oof[va] = clf.predict_proba(X_va)[:, 1]
        except ValueError:
            oof[va] = 0.5
    return oof


def run_label_issues(
    dataset: ValidatedDataset,
    top_n: int = 25,
    stopwords: frozenset[str] = frozenset(),
    random_state: int = 42,
) -> DiagnosticResult:
    """Rank highest-confidence disagreements to surface likely mislabeled documents."""
    y = dataset.y
    if dataset.y_proba is not None:
        probs = dataset.y_proba
        source = "user y_proba"
    else:
        probs = _oof_baseline_proba(
            dataset.texts,
            y,
            stopwords=stopwords,
            ngram_range=(1, 2),
            use_tfidf=True,
            random_state=random_state,
        )
        source = "5-fold CV TF-IDF baseline"

    # Self-confidence disagreement: probability assigned to the OPPOSITE class of the given label
    disagreement = np.where(y == 1, 1.0 - probs, probs)
    pred_bin = (probs >= 0.5).astype(np.int8)

    issues_df = (
        pd.DataFrame(
            {
                "doc_index": np.arange(len(y)),
                "given_label": dataset.class_labels.to_numpy(),
                "suggested_label": np.where(pred_bin == 1, dataset.pos_name, dataset.neg_name),
                "pos_proba": np.round(probs, 4),
                "disagreement_score": np.round(disagreement, 4),
                "is_disagreement": pred_bin != y,
                "snippet": [truncate_snippet(str(t), 150) for t in dataset.texts],
            }
        )
        .sort_values("disagreement_score", ascending=False)
        .reset_index(drop=True)
    )

    high_conf_mask = issues_df["disagreement_score"] >= 0.75
    n_high_conf = int(high_conf_mask.sum())
    high_conf_pct = n_high_conf / max(len(y), 1) * 100.0

    warnings: list[DiagnosticWarning] = []
    if n_high_conf > 0:
        sev: Severity = "warning" if high_conf_pct >= 2.0 else "info"
        warnings.append(
            DiagnosticWarning(
                severity=sev,
                category="Potential Label Noise",
                message=(
                    f"Found {n_high_conf:,} documents ({high_conf_pct:.1f}%) with high-confidence "
                    f"label disagreement (≥0.75) according to {source}. Review top suspects in `.data`."
                ),
                evidence={"n_high_conf_disagreements": n_high_conf, "pct": round(high_conf_pct, 2)},
            )
        )

    top_df = issues_df.head(top_n).reset_index(drop=True)
    chart = build_label_issues_chart(
        issues_df=issues_df,
        top_df=top_df,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        source_label=source,
    )

    return DiagnosticResult(
        name="label_issues",
        title="Suspected Label Noise & High-Confidence Disagreements",
        chart=chart,
        data=top_df,
        metrics={
            "probability_source": source,
            "high_conf_suspects": n_high_conf,
            "high_conf_pct": round(high_conf_pct, 2),
            "max_disagreement": round(float(issues_df["disagreement_score"].iloc[0]), 4)
            if not issues_df.empty
            else 0.0,
        },
        warnings=warnings,
        extras={"all_scores": issues_df},
        description=(
            f"Ranks examples where {source} strongly disagrees with the ground-truth label "
            "(disagreement score closer to 1.0 = stronger label-noise suspect)."
        ),
    )


def run_model_vs_baseline(
    dataset: ValidatedDataset,
    stopwords: frozenset[str] = frozenset(),
    surface_df: pd.DataFrame | None = None,
    random_state: int = 42,
) -> DiagnosticResult:
    """Benchmark user's model against simple metadata and bag-of-words baselines."""
    y = dataset.y
    y_pred = _require_predictions(dataset, "model_vs_baseline")
    y_proba = dataset.y_proba

    feat_df = surface_df if surface_df is not None else extract_surface_features(dataset.texts)
    meta_auc, _ = compute_metadata_canary_auc(feat_df, y, random_state=random_state)

    # Compute OOF probabilities for Metadata, Unigram BoW, and TF-IDF (1-2)-gram
    bow_proba = _oof_baseline_proba(
        dataset.texts,
        y,
        stopwords=stopwords,
        ngram_range=(1, 1),
        use_tfidf=False,
        random_state=random_state,
    )
    tfidf_proba = _oof_baseline_proba(
        dataset.texts,
        y,
        stopwords=stopwords,
        ngram_range=(1, 2),
        use_tfidf=True,
        random_state=random_state,
    )

    # Also compute metadata OOF predictions for F1/accuracy comparison
    meta_f1 = float("nan")
    meta_acc = float("nan")
    if len(y) >= 4 and min((y == 1).sum(), (y == 0).sum()) >= 2:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X_m = feat_df.to_numpy(dtype=float)
        cv = StratifiedKFold(n_splits=_safe_cv_splits(y), shuffle=True, random_state=random_state)
        meta_oof = np.zeros(len(y), dtype=float)
        for tr, va in cv.split(X_m, y):
            p = Pipeline(
                [
                    ("s", StandardScaler()),
                    ("c", LogisticRegression(max_iter=1000, random_state=random_state)),
                ]
            )
            p.fit(X_m[tr], y[tr])
            meta_oof[va] = p.predict_proba(X_m[va])[:, 1]
        meta_pred = (meta_oof >= 0.5).astype(np.int8)
        meta_f1 = float(f1_score(y, meta_pred, zero_division=0))
        meta_acc = float(accuracy_score(y, meta_pred))

    user_f1 = float(f1_score(y, y_pred, zero_division=0))
    user_acc = float(accuracy_score(y, y_pred))
    user_auc = float(roc_auc_score(y, y_proba)) if y_proba is not None else float("nan")

    bow_auc = float(roc_auc_score(y, bow_proba))
    bow_f1 = float(f1_score(y, (bow_proba >= 0.5).astype(np.int8), zero_division=0))
    bow_acc = float(accuracy_score(y, (bow_proba >= 0.5).astype(np.int8)))

    tfidf_auc = float(roc_auc_score(y, tfidf_proba))
    tfidf_f1 = float(f1_score(y, (tfidf_proba >= 0.5).astype(np.int8), zero_division=0))
    tfidf_acc = float(accuracy_score(y, (tfidf_proba >= 0.5).astype(np.int8)))

    bench_df = pd.DataFrame(
        [
            {
                "model": "Your Model",
                "roc_auc": round(user_auc, 4) if not np.isnan(user_auc) else None,
                "f1": round(user_f1, 4),
                "accuracy": round(user_acc, 4),
                "kind": "user",
            },
            {
                "model": "TF-IDF (1-2)-gram Linear",
                "roc_auc": round(tfidf_auc, 4),
                "f1": round(tfidf_f1, 4),
                "accuracy": round(tfidf_acc, 4),
                "kind": "baseline",
            },
            {
                "model": "Unigram BoW Linear",
                "roc_auc": round(bow_auc, 4),
                "f1": round(bow_f1, 4),
                "accuracy": round(bow_acc, 4),
                "kind": "baseline",
            },
            {
                "model": "Metadata-Only Canary",
                "roc_auc": round(meta_auc, 4),
                "f1": round(meta_f1, 4) if not np.isnan(meta_f1) else None,
                "accuracy": round(meta_acc, 4) if not np.isnan(meta_acc) else None,
                "kind": "canary",
            },
        ]
    )

    warnings: list[DiagnosticWarning] = []
    if not np.isnan(user_auc) and tfidf_auc >= user_auc - 0.015:
        warnings.append(
            DiagnosticWarning(
                severity="info",
                category="Shallow Keyword Baseline Parity",
                message=(
                    f"A simple TF-IDF linear baseline (AUC={tfidf_auc:.3f}) matches or nearly matches "
                    f"your model (AUC={user_auc:.3f}). Gains may be driven by surface keywords rather than deep semantics."
                ),
                evidence={"user_auc": round(user_auc, 4), "tfidf_auc": round(tfidf_auc, 4)},
            )
        )
    if not np.isnan(user_auc) and meta_auc >= user_auc - 0.05:
        warnings.append(
            DiagnosticWarning(
                severity="critical",
                category="Metadata Canary Near Model Performance",
                message=(
                    f"Non-semantic metadata alone achieves AUC={meta_auc:.3f} vs your model's {user_auc:.3f}!"
                ),
                evidence={"user_auc": round(user_auc, 4), "metadata_auc": round(meta_auc, 4)},
            )
        )

    chart = build_model_vs_baseline_chart(bench_df=bench_df)

    metrics: dict[str, object] = {
        "user_f1": round(user_f1, 4),
        "tfidf_baseline_f1": round(tfidf_f1, 4),
        "metadata_canary_auc": round(meta_auc, 4),
    }
    if not np.isnan(user_auc):
        metrics["user_auc"] = round(user_auc, 4)
        metrics["tfidf_baseline_auc"] = round(tfidf_auc, 4)
        metrics["auc_lift_over_tfidf"] = round(user_auc - tfidf_auc, 4)

    return DiagnosticResult(
        name="model_vs_baseline",
        title="Model vs. Interpretable Baselines Benchmark",
        chart=chart,
        data=bench_df,
        metrics=metrics,
        warnings=warnings,
        description=(
            "Compares your model's predictions against transparent CV baselines to verify whether "
            "performance comes from genuine semantic modeling or simple keywords/metadata."
        ),
    )
