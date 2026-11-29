"""Model error slicing, suspected label noise detection, and interpretable baseline benchmarking."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from textray.core.cv import BaselineCache, cached_metadata_canary, cached_text_baseline
from textray.core.result import DiagnosticResult, DiagnosticWarning, Severity
from textray.core.text_utils import truncate_snippet
from textray.core.validation import ValidatedDataset
from textray.diagnostics.artifacts import extract_surface_features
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


TRAIN_SPLIT_NAMES = frozenset({"train", "training", "trn", "fit"})


def evaluation_mask(
    dataset: ValidatedDataset, eval_splits: Sequence[str] | None = None
) -> tuple[np.ndarray, str, list[DiagnosticWarning]]:
    """Rows on which to score the user's predictions.

    Without ``split_col`` every row is used. With it, rows whose split is in ``eval_splits``
    are used; by default that is every split not named like a training split ("train",
    "training", "trn", "fit"), so in-sample training predictions don't inflate the metrics.
    """
    n = len(dataset.y)
    warnings: list[DiagnosticWarning] = []
    if dataset.splits is None:
        if eval_splits:
            raise ValueError("eval_splits was given but the analyzer has no split_col.")
        return np.ones(n, dtype=bool), "all rows", warnings

    split_vals = dataset.splits.to_numpy().astype(str)
    if eval_splits:
        wanted = {str(v) for v in eval_splits}
        mask = np.isin(split_vals, list(wanted))
        if not mask.any():
            raise ValueError(
                f"No rows have a split in {sorted(wanted)}. "
                f"Available splits: {sorted(set(split_vals))}."
            )
        return mask, ", ".join(sorted(wanted)), warnings

    is_train = np.array([v.strip().lower() in TRAIN_SPLIT_NAMES for v in split_vals])
    if is_train.all():
        warnings.append(
            DiagnosticWarning(
                severity="warning",
                category="In-Sample Model Metrics",
                message=(
                    "Every row is in a training split, so model metrics are computed on rows the "
                    "model was trained on and are likely optimistic. Pass eval_splits=[...] to choose."
                ),
            )
        )
        return np.ones(n, dtype=bool), "all rows (training only)", warnings
    if not is_train.any():
        return np.ones(n, dtype=bool), "all rows", warnings
    label = ", ".join(sorted(set(split_vals[~is_train])))
    return ~is_train, label, warnings


def _safe_auc(y: np.ndarray, proba: np.ndarray | None) -> float:
    if proba is None or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, proba))


def run_error_analysis(
    dataset: ValidatedDataset,
    top_n: int = 15,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    eval_splits: Sequence[str] | None = None,
) -> DiagnosticResult:
    """Slice predictions into TP/FP/TN/FN and surface terms driving False Positives & False Negatives.

    With ``split_col``, only evaluation rows are used (see :func:`evaluation_mask`).
    """
    all_pred = _require_predictions(dataset, "error_analysis")
    eval_mask, eval_label, split_warnings = evaluation_mask(dataset, eval_splits)
    y = dataset.y[eval_mask]
    y_pred = all_pred[eval_mask]
    y_proba = dataset.y_proba[eval_mask] if dataset.y_proba is not None else None
    eval_texts = dataset.texts[eval_mask].reset_index(drop=True)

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
    auc_val = _safe_auc(y, y_proba)
    auc = None if np.isnan(auc_val) else auc_val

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
            texts=eval_texts.loc[neg_slice].reset_index(drop=True),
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
            texts=eval_texts.loc[pos_slice].reset_index(drop=True),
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

    term_tables = [df for df in [fp_terms_df, fn_terms_df] if not df.empty]
    combined_terms = pd.concat(term_tables, ignore_index=True) if term_tables else pd.DataFrame()

    proba_df = pd.DataFrame()
    if y_proba is not None:
        outcome_arr = np.where(
            tp_mask, "TP", np.where(tn_mask, "TN", np.where(fp_mask, "FP", "FN"))
        )
        proba_df = pd.DataFrame({"outcome": outcome_arr, "y_proba": y_proba})

    warnings: list[DiagnosticWarning] = list(split_warnings)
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
        "eval_rows": int(eval_mask.sum()),
        "eval_splits": eval_label,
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
            f"Shows where your model was right and where it slipped up (scored on: {eval_label}). "
            f"TP and TN are correct guesses; FP are false alarms (guessed '{dataset.pos_name}' when it "
            f"wasn't); FN are misses (failed to spot a real '{dataset.pos_name}'). The bottom charts "
            "highlight which words most often show up when the model gets fooled."
        ),
    )


def run_label_issues(
    dataset: ValidatedDataset,
    top_n: int = 25,
    stopwords: frozenset[str] = frozenset(),
    random_state: int = 42,
    cache: BaselineCache | None = None,
) -> DiagnosticResult:
    """Rank highest-confidence disagreements to surface likely mislabeled documents."""
    y = dataset.y
    if dataset.y_proba is not None:
        probs = dataset.y_proba
        source = "user y_proba"
    else:
        probs = cached_text_baseline(cache, dataset.texts, y, stopwords, random_state=random_state)
        source = "5-fold CV TF-IDF baseline"

    # Self-confidence disagreement: probability assigned to the OPPOSITE class of the given label
    disagreement = np.where(y == 1, 1.0 - probs, probs)
    pred_bin = (probs >= 0.5).astype(np.int8)

    issues_df = (
        pd.DataFrame(
            {
                "doc_index": dataset.index_labels(np.arange(len(y))),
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
            f"Finds documents where the label in your dataset strongly clashes with what {source} "
            "expects. Scores closer to 1.0 (highlighted in red) are the strongest suspects for human "
            "labeling mistakes or tricky edge cases—hover over the bars or open the table to inspect them."
        ),
    )


def run_model_vs_baseline(
    dataset: ValidatedDataset,
    stopwords: frozenset[str] = frozenset(),
    surface_df: pd.DataFrame | None = None,
    random_state: int = 42,
    cache: BaselineCache | None = None,
    eval_splits: Sequence[str] | None = None,
) -> DiagnosticResult:
    """Benchmark user's model against simple metadata and bag-of-words baselines.

    Baselines are out-of-fold over the whole corpus. Every model, yours included, is scored
    on the same evaluation rows: with ``split_col`` that excludes training rows by default.
    """
    y_all = dataset.y
    pred_all = _require_predictions(dataset, "model_vs_baseline")
    eval_mask, eval_label, split_warnings = evaluation_mask(dataset, eval_splits)

    feat_df = surface_df if surface_df is not None else extract_surface_features(dataset.texts)
    canary = cached_metadata_canary(cache, feat_df, y_all, random_state=random_state)
    bow_all = cached_text_baseline(
        cache,
        dataset.texts,
        y_all,
        stopwords,
        use_tfidf=False,
        ngram_range=(1, 1),
        random_state=random_state,
    )
    tfidf_all = cached_text_baseline(
        cache, dataset.texts, y_all, stopwords, random_state=random_state
    )

    y = y_all[eval_mask]
    y_pred = pred_all[eval_mask]
    y_proba = dataset.y_proba[eval_mask] if dataset.y_proba is not None else None

    def _scores(proba: np.ndarray) -> tuple[float, float, float]:
        pred = (proba >= 0.5).astype(np.int8)
        return (
            _safe_auc(y, proba),
            float(f1_score(y, pred, zero_division=0)),
            float(accuracy_score(y, pred)),
        )

    user_f1 = float(f1_score(y, y_pred, zero_division=0))
    user_acc = float(accuracy_score(y, y_pred))
    user_auc = _safe_auc(y, y_proba)
    meta_auc, meta_f1, meta_acc = _scores(canary.oof[eval_mask])
    bow_auc, bow_f1, bow_acc = _scores(bow_all[eval_mask])
    tfidf_auc, tfidf_f1, tfidf_acc = _scores(tfidf_all[eval_mask])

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
                "roc_auc": _round_or_none(tfidf_auc),
                "f1": round(tfidf_f1, 4),
                "accuracy": round(tfidf_acc, 4),
                "kind": "baseline",
            },
            {
                "model": "Unigram BoW Linear",
                "roc_auc": _round_or_none(bow_auc),
                "f1": round(bow_f1, 4),
                "accuracy": round(bow_acc, 4),
                "kind": "baseline",
            },
            {
                "model": "Metadata-Only Canary",
                "roc_auc": _round_or_none(meta_auc),
                "f1": round(meta_f1, 4),
                "accuracy": round(meta_acc, 4),
                "kind": "canary",
            },
        ]
    )

    warnings: list[DiagnosticWarning] = list(split_warnings)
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
        "metadata_canary_auc": _round_or_none(meta_auc),
        "eval_rows": int(eval_mask.sum()),
        "eval_splits": eval_label,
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
            f"Checks whether your model truly beats much simpler baselines on the same rows ({eval_label}): "
            "a metadata-only model (no words at all), a basic single-word model, and a simple phrase model. "
            "If a simple baseline nearly ties your model, easy keywords or formatting may be doing most of the work."
        ),
    )


def _round_or_none(value: float) -> float | None:
    return None if np.isnan(value) else round(value, 4)
