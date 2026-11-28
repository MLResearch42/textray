"""Exact duplicate, TF-IDF cosine near-duplicate, label conflict, and split-leakage detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from textray.core.result import DiagnosticResult, DiagnosticWarning
from textray.core.text_utils import truncate_snippet
from textray.core.validation import ValidatedDataset
from textray.visuals.artifact_charts import build_duplicates_chart


def run_duplicates(
    dataset: ValidatedDataset,
    near_threshold: float = 0.95,
    max_pairs: int = 2000,
    chunk_size: int = 1000,
) -> DiagnosticResult:
    """Detect exact duplicates, near-duplicates, cross-class label conflicts, and split leakage."""
    if not (0.5 <= near_threshold <= 1.0):
        raise ValueError("near_threshold must be between 0.5 and 1.0.")

    texts = dataset.texts
    y = dataset.y
    cls_labels = dataset.class_labels
    splits = dataset.splits
    n_docs = len(texts)

    # 1. Exact normalized duplicates
    norm_texts = texts.str.lower().str.split().str.join(" ")
    groups: dict[str, list[int]] = {}
    for idx, nt in enumerate(norm_texts):
        if not nt:
            continue
        groups.setdefault(nt, []).append(idx)

    seen_pairs: set[tuple[int, int]] = set()
    pair_rows: list[dict[str, object]] = []
    exact_doc_indices: set[int] = set()

    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        exact_doc_indices.update(idxs)
        for pos_i in range(len(idxs)):
            for pos_j in range(pos_i + 1, len(idxs)):
                if len(pair_rows) >= max_pairs:
                    break
                i, j = idxs[pos_i], idxs[pos_j]
                seen_pairs.add((i, j))
                pair_rows.append(_make_pair_row(i, j, 1.0, "exact", texts, y, cls_labels, splits))

    # 2. Near-duplicates via L2-normalized sparse TF-IDF chunked cosine multiplication
    near_doc_indices: set[int] = set()
    if n_docs >= 2 and near_threshold < 1.0:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=20000,
            sublinear_tf=True,
        )
        try:
            X = vec.fit_transform(norm_texts)
            for start in range(0, n_docs, chunk_size):
                end = min(n_docs, start + chunk_size)
                sim_block = (X[start:end] @ X.T).tocoo()
                for local_i, j, val in zip(
                    sim_block.row, sim_block.col, sim_block.data, strict=False
                ):
                    i = start + int(local_i)
                    j = int(j)
                    if j <= i or val < near_threshold:
                        continue
                    if (i, j) in seen_pairs:
                        continue
                    near_doc_indices.add(i)
                    near_doc_indices.add(j)
                    seen_pairs.add((i, j))
                    if len(pair_rows) < max_pairs:
                        pair_rows.append(
                            _make_pair_row(
                                i,
                                j,
                                float(val),
                                "near_duplicate",
                                texts,
                                y,
                                cls_labels,
                                splits,
                            )
                        )
        except ValueError:
            pass

    pairs_df = pd.DataFrame(
        pair_rows,
        columns=[
            "doc_idx_a",
            "doc_idx_b",
            "similarity",
            "match_type",
            "class_a",
            "class_b",
            "label_conflict",
            "split_a",
            "split_b",
            "split_leak",
            "snippet_a",
            "snippet_b",
        ],
    )
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(
            ["label_conflict", "split_leak", "similarity"], ascending=[False, False, False]
        ).reset_index(drop=True)

    n_exact_pairs = int((pairs_df["match_type"] == "exact").sum()) if not pairs_df.empty else 0
    n_near_pairs = (
        int((pairs_df["match_type"] == "near_duplicate").sum()) if not pairs_df.empty else 0
    )
    n_conflicts = int(pairs_df["label_conflict"].sum()) if not pairs_df.empty else 0
    n_split_leaks = int(pairs_df["split_leak"].sum()) if not pairs_df.empty else 0
    affected_docs = len(exact_doc_indices | near_doc_indices)
    dup_doc_pct = affected_docs / max(n_docs, 1) * 100.0

    summary_rows = [
        {"category": "Exact Duplicate Pairs", "count": n_exact_pairs},
        {"category": f"Near-Duplicate Pairs (≥{near_threshold:.2f})", "count": n_near_pairs},
        {"category": "Cross-Class Label Conflicts", "count": n_conflicts},
    ]
    if splits is not None:
        summary_rows.append({"category": "Cross-Split Leakage Pairs", "count": n_split_leaks})
    summary_df = pd.DataFrame(summary_rows)

    warnings: list[DiagnosticWarning] = []
    if n_conflicts > 0:
        warnings.append(
            DiagnosticWarning(
                severity="critical",
                category="Contradictory Duplicate Labels",
                message=(
                    f"Found {n_conflicts:,} exact/near-duplicate pairs with OPPOSITE class labels. "
                    "These create irreducible label noise and confuse training."
                ),
                evidence={"n_label_conflicts": n_conflicts},
            )
        )
    if n_split_leaks > 0:
        warnings.append(
            DiagnosticWarning(
                severity="critical",
                category="Train/Test Split Leakage",
                message=(
                    f"Found {n_split_leaks:,} exact/near-duplicate pairs appearing across different "
                    "splits. Evaluation metrics are likely inflated."
                ),
                evidence={"n_split_leaks": n_split_leaks},
            )
        )
    if dup_doc_pct >= 5.0:
        warnings.append(
            DiagnosticWarning(
                severity="warning",
                category="High Duplicate Rate",
                message=(
                    f"{dup_doc_pct:.1f}% of documents ({affected_docs:,}/{n_docs:,}) participate in "
                    "exact or near-duplicate pairs."
                ),
                evidence={"duplicate_doc_pct": round(dup_doc_pct, 2)},
            )
        )

    chart = build_duplicates_chart(summary_df=summary_df)

    return DiagnosticResult(
        name="duplicates",
        title="Duplicate, Near-Duplicate & Leakage Audit",
        chart=chart,
        data=pairs_df,
        metrics={
            "exact_pairs": n_exact_pairs,
            "near_duplicate_pairs": n_near_pairs,
            "label_conflicts": n_conflicts,
            "split_leak_pairs": n_split_leaks,
            "affected_doc_pct": round(dup_doc_pct, 2),
        },
        warnings=warnings,
        extras={"summary": summary_df},
        description=(
            f"Detects exact duplicates and TF-IDF cosine near-duplicates (≥{near_threshold:.2f}), "
            "flagging opposite-label conflicts and cross-split leakage."
        ),
    )


def _make_pair_row(
    i: int,
    j: int,
    sim: float,
    match_type: str,
    texts: pd.Series,
    y: np.ndarray,
    cls_labels: pd.Series,
    splits: pd.Series | None,
) -> dict[str, object]:
    split_a = str(splits.iloc[i]) if splits is not None else ""
    split_b = str(splits.iloc[j]) if splits is not None else ""
    return {
        "doc_idx_a": i,
        "doc_idx_b": j,
        "similarity": round(sim, 4),
        "match_type": match_type,
        "class_a": str(cls_labels.iloc[i]),
        "class_b": str(cls_labels.iloc[j]),
        "label_conflict": bool(y[i] != y[j]),
        "split_a": split_a,
        "split_b": split_b,
        "split_leak": bool(splits is not None and split_a != split_b),
        "snippet_a": truncate_snippet(str(texts.iloc[i]), 110),
        "snippet_b": truncate_snippet(str(texts.iloc[j]), 110),
    }
