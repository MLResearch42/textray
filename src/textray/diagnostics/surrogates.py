"""Interpretable surrogate models: shallow Decision Tree and sparse Linear Drivers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from textray.core.cv import can_cross_validate, oof_predict
from textray.core.result import DiagnosticResult, DiagnosticWarning, Severity
from textray.core.text_utils import (
    ARTIFACT_PATTERNS,
    VECTORIZER_TOKEN_PATTERN,
    mask_terms_series,
    truncate_snippet,
)
from textray.core.validation import ValidatedDataset
from textray.visuals.tree_chart import build_decision_tree_chart, build_linear_drivers_chart

_SKLEARN_VERSION = re.match(r"(\d+)\.(\d+)", sklearn.__version__)
_SKLEARN_HAS_L1_RATIO_API = _SKLEARN_VERSION is not None and (
    int(_SKLEARN_VERSION[1]),
    int(_SKLEARN_VERSION[2]),
) >= (1, 8)


def _build_vectorizer(
    representation: Literal["tfidf", "count"],
    ngram_range: tuple[int, int],
    stopwords: frozenset[str],
    n_docs: int,
    max_features: int = 8000,
) -> TfidfVectorizer | CountVectorizer:
    stop_list = sorted(stopwords) if stopwords else None
    min_df = 2 if n_docs >= 15 else 1
    token_pattern = VECTORIZER_TOKEN_PATTERN
    if representation == "count":
        return CountVectorizer(
            ngram_range=ngram_range,
            stop_words=stop_list,
            min_df=min_df,
            max_features=max_features,
            token_pattern=token_pattern,
        )
    if representation == "tfidf":
        return TfidfVectorizer(
            ngram_range=ngram_range,
            stop_words=stop_list,
            min_df=min_df,
            max_features=max_features,
            token_pattern=token_pattern,
        )
    raise ValueError("representation must be 'tfidf' or 'count'.")


def _make_logreg(penalty: Literal["l1", "l2"], C: float, random_state: int) -> LogisticRegression:
    """L1 or L2 logistic regression on any supported scikit-learn version.

    scikit-learn 1.8 deprecated ``penalty=`` in favour of ``l1_ratio`` (1.0 = L1, 0.0 = L2),
    but versions before 1.8 ignore ``l1_ratio`` unless ``penalty="elasticnet"``. Passing only
    ``l1_ratio`` there would silently fit L2, so pick the argument by version.
    """
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    common: dict[str, object] = {
        "C": C,
        "solver": solver,
        "max_iter": 1000,
        "random_state": random_state,
    }
    if _SKLEARN_HAS_L1_RATIO_API:
        return LogisticRegression(l1_ratio=1.0 if penalty == "l1" else 0.0, **common)
    return LogisticRegression(penalty=penalty, **common)


def run_decision_tree(
    dataset: ValidatedDataset,
    max_depth: int = 3,
    representation: Literal["tfidf", "count"] = "tfidf",
    ngram_range: tuple[int, int] = (1, 2),
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> DiagnosticResult:
    """Fit a shallow interpretable decision tree and render a clean Altair node-link diagram."""
    cleaned = mask_terms_series(dataset.texts, exclude_terms)
    y = dataset.y
    n_docs = len(cleaned)
    eff_min_leaf = max(1, min(min_samples_leaf, max(1, n_docs // 20)))

    vec = _build_vectorizer(representation, ngram_range, stopwords, n_docs)
    try:
        X = vec.fit_transform(cleaned)
    except ValueError:
        return DiagnosticResult(
            name="decision_tree",
            title=f"Shallow Decision Tree Surrogate (depth ≤ {max_depth})",
            chart=None,
            data=pd.DataFrame(),
            metrics={
                "root_split_term": "(none)",
                "tree_cv_auc": 0.5,
                "n_leaves": 0,
                "representation": representation,
            },
            warnings=[
                DiagnosticWarning(
                    severity="warning",
                    category="Empty Vocabulary",
                    message=(
                        "No usable tokens remained after stopword removal and exclude_terms masking; "
                        "cannot fit decision tree surrogate."
                    ),
                )
            ],
            extras={"nodes": pd.DataFrame(), "edges": pd.DataFrame()},
            description="No vocabulary terms available to build a decision tree.",
        )
    feature_names = vec.get_feature_names_out()

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=eff_min_leaf,
        class_weight="balanced",
        random_state=random_state,
    )
    clf.fit(X, y)

    # Leak-free CV ROC-AUC for the shallow tree
    tree_cv_auc = 0.5
    if can_cross_validate(y):
        arr = cleaned.to_numpy()

        def _tree_fold(tr: np.ndarray, va: np.ndarray) -> np.ndarray:
            v_f = _build_vectorizer(representation, ngram_range, stopwords, len(tr))
            X_tr = v_f.fit_transform(arr[tr])
            m = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_leaf=max(1, min(eff_min_leaf, len(tr) // 15)),
                class_weight="balanced",
                random_state=random_state,
            )
            m.fit(X_tr, y[tr])
            return m.predict_proba(v_f.transform(arr[va]))[:, 1]

        tree_cv_auc = float(roc_auc_score(y, oof_predict(y, _tree_fold, random_state)))

    # Traverse sklearn tree to compute clean layout coordinates, node metadata, and human rules
    tree = clf.tree_
    # Map each document to all nodes along its path to grab representative snippets & raw counts
    decision_path = clf.decision_path(X).tocsc()

    # Compute x-coordinates cleanly via in-order leaf indexing (guarantees zero overlap)
    leaf_counter = [0]
    x_pos: dict[int, float] = {}
    depths: dict[int, int] = {}

    def _layout(node_id: int, depth: int) -> float:
        depths[node_id] = depth
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == right:  # leaf
            x = float(leaf_counter[0])
            leaf_counter[0] += 1
            x_pos[node_id] = x
            return x
        lx = _layout(left, depth + 1)
        rx = _layout(right, depth + 1)
        x = 0.5 * (lx + rx)
        x_pos[node_id] = x
        return x

    _layout(0, 0)
    actual_max_depth = max(depths.values()) if depths else 0

    node_rows: list[dict[str, object]] = []
    edge_rows: list[dict[str, object]] = []
    rule_rows: list[dict[str, object]] = []

    def _collect(node_id: int, path_conditions: list[str]) -> None:
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        is_leaf = left == right

        doc_ids = decision_path.indices[
            decision_path.indptr[node_id] : decision_path.indptr[node_id + 1]
        ]
        node_y = y[doc_ids]
        n_samp = len(doc_ids)
        pos_c = int(node_y.sum())
        neg_c = int(n_samp - pos_c)
        pos_pct = pos_c / max(n_samp, 1) * 100.0
        pred_cls = dataset.pos_name if pos_pct >= 50.0 else dataset.neg_name

        # Grab one illustrative snippet matching predicted class
        snippet = ""
        if n_samp > 0:
            target = 1 if pos_pct >= 50.0 else 0
            cand = [d for d in doc_ids if y[d] == target]
            chosen = cand[0] if cand else doc_ids[0]
            snippet = truncate_snippet(str(dataset.texts.iloc[chosen]), 150)

        if not is_leaf:
            feat_idx = int(tree.feature[node_id])
            term = str(feature_names[feat_idx])
            thresh = float(tree.threshold[node_id])
            is_presence_split = (representation == "count" and thresh <= 0.5) or (
                representation == "tfidf" and thresh <= 0.02
            )
            left_cond = f"NOT '{term}'" if is_presence_split else f"'{term}' ≤ {thresh:.2f}"
            right_cond = f"HAS '{term}'" if is_presence_split else f"'{term}' > {thresh:.2f}"
            label_line1 = f"Split: {term}"
            label_line2 = f"n={n_samp:,} ({pos_pct:.0f}% {dataset.pos_name})"
        else:
            term = ""
            thresh = float("nan")
            left_cond = ""
            right_cond = ""
            label_line1 = f"→ {pred_cls}"
            label_line2 = f"n={n_samp:,} ({pos_pct:.0f}% {dataset.pos_name})"

        rule_str = " AND ".join(path_conditions) if path_conditions else "(root)"
        node_rows.append(
            {
                "node_id": node_id,
                "depth": depths[node_id],
                "x": x_pos[node_id],
                "y": float(actual_max_depth - depths[node_id]),
                "is_leaf": is_leaf,
                "split_term": term,
                "threshold": None if is_leaf else round(thresh, 4),
                "n_samples": n_samp,
                "pos_count": pos_c,
                "neg_count": neg_c,
                "pos_pct": round(pos_pct, 1),
                "predicted_class": pred_cls,
                "label_line1": label_line1,
                "label_line2": label_line2,
                "rule_path": rule_str,
                "example_snippet": snippet,
            }
        )

        if is_leaf:
            rule_rows.append(
                {
                    "leaf_id": node_id,
                    "predicted_class": pred_cls,
                    "n_samples": n_samp,
                    "pos_count": pos_c,
                    "neg_count": neg_c,
                    "pos_pct": round(pos_pct, 1),
                    "rule": rule_str,
                    "example_snippet": snippet,
                }
            )
        else:
            for child_id, cond_label, side in [
                (left, left_cond, "left"),
                (right, right_cond, "right"),
            ]:
                edge_rows.append(
                    {
                        "parent_id": node_id,
                        "child_id": child_id,
                        "x": x_pos[node_id],
                        "y": float(actual_max_depth - depths[node_id]),
                        "x2": x_pos[child_id],
                        "y2": float(actual_max_depth - depths[child_id]),
                        "mid_x": 0.5 * (x_pos[node_id] + x_pos[child_id]),
                        "mid_y": 0.5
                        * (
                            float(actual_max_depth - depths[node_id])
                            + float(actual_max_depth - depths[child_id])
                        ),
                        "branch_label": cond_label,
                        "side": side,
                    }
                )
                _collect(child_id, [*path_conditions, cond_label])

    _collect(0, [])

    nodes_df = pd.DataFrame(node_rows)
    edges_df = pd.DataFrame(edge_rows)
    rules_df = (
        pd.DataFrame(rule_rows).sort_values("n_samples", ascending=False).reset_index(drop=True)
    )

    # Check if root / top splits are artifact terms!
    warnings: list[DiagnosticWarning] = []
    root_term = (
        str(nodes_df.loc[nodes_df["node_id"] == 0, "split_term"].iloc[0])
        if not nodes_df.empty
        else ""
    )
    top_splits = nodes_df[(~nodes_df["is_leaf"]) & (nodes_df["depth"] <= 1)]["split_term"].tolist()
    for sp in top_splits:
        if ARTIFACT_PATTERNS["months"].search(sp) or ARTIFACT_PATTERNS["years"].search(sp):
            sev: Severity = "critical" if sp == root_term else "warning"
            pos_desc = "ROOT split" if sp == root_term else "top-level split"
            warnings.append(
                DiagnosticWarning(
                    severity=sev,
                    category="Artifact Decision-Tree Split",
                    message=(
                        f"Shallow decision tree's {pos_desc} is on date/time token '{sp}'. "
                        f"Re-run with exclude_terms=['{sp}'] to inspect underlying semantic splits."
                    ),
                    evidence={"split_term": sp, "is_root": sp == root_term},
                )
            )
            break
        if ARTIFACT_PATTERNS["page_numbers"].search(sp) or sp.isdigit():
            warnings.append(
                DiagnosticWarning(
                    severity="warning",
                    category="Numeric/Boilerplate Tree Split",
                    message=f"Top-level decision tree split is on non-semantic token '{sp}'.",
                    evidence={"split_term": sp},
                )
            )
            break

    chart = build_decision_tree_chart(
        nodes_df=nodes_df,
        edges_df=edges_df,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        tree_cv_auc=tree_cv_auc,
        representation=representation,
    )

    return DiagnosticResult(
        name="decision_tree",
        title=f"Shallow Decision Tree Surrogate (depth ≤ {max_depth})",
        chart=chart,
        data=rules_df,
        metrics={
            "root_split_term": root_term or "(single leaf)",
            "tree_cv_auc": round(tree_cv_auc, 4),
            "n_leaves": len(rules_df),
            "representation": representation,
        },
        warnings=warnings,
        extras={"nodes": nodes_df, "edges": edges_df},
        description=(
            f"Builds a simple yes/no flowchart (at most {max_depth} steps deep) that sorts documents "
            f"into groups using just a few words (measured by {representation.upper()}). Read it from "
            "top to bottom and hover over any box to see an example message. If the very first split is "
            "a date, page number, or header instead of real meaning, your dataset likely has a shortcut."
        ),
    )


def run_linear_drivers(
    dataset: ValidatedDataset,
    top_n: int = 20,
    penalty: Literal["l1", "l2"] = "l2",
    ngram_range: tuple[int, int] = (1, 2),
    C: float = 1.0,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    random_state: int = 42,
) -> DiagnosticResult:
    """Fit a regularized linear surrogate and chart the strongest positive/negative term drivers."""
    if penalty not in {"l1", "l2"}:
        raise ValueError("penalty must be 'l1' or 'l2'.")

    cleaned = mask_terms_series(dataset.texts, exclude_terms)
    y = dataset.y
    n_docs = len(cleaned)
    vec = _build_vectorizer("tfidf", ngram_range, stopwords, n_docs)
    try:
        X = vec.fit_transform(cleaned)
    except ValueError:
        return DiagnosticResult(
            name="linear_drivers",
            title=f"Regularized Linear Feature Drivers ({penalty.upper()} Logistic Regression)",
            chart=None,
            data=pd.DataFrame(),
            metrics={
                "linear_cv_auc": 0.5,
                "penalty": penalty,
                "nonzero_features": 0,
                f"top_{dataset.pos_name}_driver": "n/a",
                f"top_{dataset.neg_name}_driver": "n/a",
            },
            warnings=[
                DiagnosticWarning(
                    severity="warning",
                    category="Empty Vocabulary",
                    message=(
                        "No usable tokens remained after stopword removal and exclude_terms masking; "
                        "cannot fit linear surrogate."
                    ),
                )
            ],
            description="No vocabulary terms available to fit linear feature drivers.",
        )
    vocab = vec.get_feature_names_out()

    clf = _make_logreg(penalty, C, random_state)
    clf.fit(X, y)
    weights = clf.coef_[0]

    # Leak-free CV ROC-AUC
    cv_auc = 0.5
    if can_cross_validate(y):
        arr = cleaned.to_numpy()

        def _linear_fold(tr: np.ndarray, va: np.ndarray) -> np.ndarray:
            v_f = _build_vectorizer("tfidf", ngram_range, stopwords, len(tr))
            X_tr = v_f.fit_transform(arr[tr])
            m = _make_logreg(penalty, C, random_state)
            m.fit(X_tr, y[tr])
            return m.predict_proba(v_f.transform(arr[va]))[:, 1]

        cv_auc = float(roc_auc_score(y, oof_predict(y, _linear_fold, random_state)))

    pos_mask = y == 1
    neg_mask = y == 0
    pos_doc_pct = (
        np.asarray((X[pos_mask] > 0).sum(axis=0)).ravel() / max(int(pos_mask.sum()), 1) * 100.0
    )
    neg_doc_pct = (
        np.asarray((X[neg_mask] > 0).sum(axis=0)).ravel() / max(int(neg_mask.sum()), 1) * 100.0
    )

    drivers_df = pd.DataFrame(
        {
            "term": vocab,
            "weight": np.round(weights, 4),
            "abs_weight": np.round(np.abs(weights), 4),
            "dominant_class": np.where(weights >= 0, dataset.pos_name, dataset.neg_name),
            "pos_doc_pct": np.round(pos_doc_pct, 2),
            "neg_doc_pct": np.round(neg_doc_pct, 2),
        }
    )
    drivers_df = (
        drivers_df[drivers_df["abs_weight"] > 1e-6]
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )

    top_pos = drivers_df[drivers_df["weight"] > 0].head(top_n)
    top_neg = drivers_df[drivers_df["weight"] < 0].tail(top_n).sort_values("weight", ascending=True)
    plot_df = pd.concat([top_pos, top_neg], ignore_index=True)

    chart = build_linear_drivers_chart(
        plot_df=plot_df,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        cv_auc=cv_auc,
        penalty=penalty,
    )

    return DiagnosticResult(
        name="linear_drivers",
        title=f"Regularized Linear Feature Drivers ({penalty.upper()} Logistic Regression)",
        chart=chart,
        data=drivers_df,
        metrics={
            "linear_cv_auc": round(cv_auc, 4),
            "penalty": penalty,
            "nonzero_features": len(drivers_df),
            f"top_{dataset.pos_name}_driver": str(drivers_df.iloc[0]["term"])
            if not drivers_df.empty
            else "n/a",
            f"top_{dataset.neg_name}_driver": str(drivers_df.iloc[-1]["term"])
            if not drivers_df.empty
            else "n/a",
        },
        warnings=[],
        description=(
            f"Lists the strongest 'push' words for a simple word-scoring model. Bars pointing right "
            f"push a prediction toward '{dataset.pos_name}'; bars pointing left push toward "
            f"'{dataset.neg_name}'. Unlike the flowchart above, this shows many clues side by side so "
            "backup shortcuts don't hide behind the first split."
        ),
    )
