"""Exact duplicate, TF-IDF cosine near-duplicate, label conflict, and split-leakage detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from textray.core.result import DiagnosticResult, DiagnosticWarning
from textray.core.text_utils import truncate_snippet
from textray.core.validation import ValidatedDataset
from textray.visuals.artifact_charts import build_duplicates_chart

_PAIR_COLUMNS = [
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
]


def run_duplicates(
    dataset: ValidatedDataset,
    near_threshold: float = 0.95,
    max_pairs: int = 2000,
    chunk_size: int = 500,
    flag_conflicts: bool = True,
) -> DiagnosticResult:
    """Detect exact duplicates, near-duplicates, cross-class label conflicts, and split leakage.

    All counts and warnings cover every pair found. ``max_pairs`` only limits how many pairs
    are listed in ``.data``; contradictory pairs are listed first, then cross-split pairs,
    then the most similar.

    With ``flag_conflicts=True`` (default), contradictory pairs (same or near-same text,
    opposite labels) raise a critical warning and every document involved is listed in
    ``extras["conflicting_docs"]``. With ``False`` they are still counted in the metrics.
    """
    if not (0.5 <= near_threshold <= 1.0):
        raise ValueError("near_threshold must be between 0.5 and 1.0.")
    if max_pairs < 0:
        raise ValueError("max_pairs must be >= 0.")

    texts = dataset.texts
    y = np.asarray(dataset.y)
    cls_labels = dataset.class_labels
    splits = dataset.splits
    split_arr = splits.to_numpy() if splits is not None else None
    n_docs = len(texts)

    # 1. Exact normalized duplicates: counted analytically per group, so nothing is capped.
    norm_texts = texts.str.lower().str.split().str.join(" ")
    group_codes, _ = pd.factorize(norm_texts.where(norm_texts != "", None), use_na_sentinel=True)
    has_text = group_codes >= 0
    groups = pd.Series(np.arange(n_docs))[has_text].groupby(group_codes[has_text]).agg(list)

    n_exact_pairs = 0
    n_conflicts = 0
    n_split_leaks = 0
    conflict_partner_counts = np.zeros(n_docs, dtype=np.int64)
    exact_doc_mask = np.zeros(n_docs, dtype=bool)
    # Candidate rows for the display table, bucketed by priority, each bucket capped.
    buckets: dict[str, list[tuple[int, int, float, str]]] = {
        "conflict": [],
        "leak": [],
        "other": [],
    }

    def _add(bucket: str, i: int, j: int, sim: float, kind: str) -> None:
        if len(buckets[bucket]) < max_pairs:
            buckets[bucket].append((min(i, j), max(i, j), sim, kind))

    for idxs_list in groups:
        if len(idxs_list) < 2:
            continue
        idxs = np.asarray(idxs_list)
        exact_doc_mask[idxs] = True
        g = len(idxs)
        pos_members = idxs[y[idxs] == 1]
        neg_members = idxs[y[idxs] == 0]
        n_exact_pairs += g * (g - 1) // 2
        n_conflicts += len(pos_members) * len(neg_members)
        conflict_partner_counts[pos_members] += len(neg_members)
        conflict_partner_counts[neg_members] += len(pos_members)
        if split_arr is not None:
            _, split_counts = np.unique(split_arr[idxs], return_counts=True)
            n_split_leaks += g * (g - 1) // 2 - int((split_counts * (split_counts - 1) // 2).sum())

        for a in pos_members:
            if len(buckets["conflict"]) >= max_pairs:
                break
            for b in neg_members:
                _add("conflict", int(a), int(b), 1.0, "exact")
        for members in (pos_members, neg_members):
            if len(buckets["leak"]) >= max_pairs and len(buckets["other"]) >= max_pairs:
                break
            for ai in range(len(members)):
                for bi in range(ai + 1, len(members)):
                    i, j = int(members[ai]), int(members[bi])
                    leak = split_arr is not None and split_arr[i] != split_arr[j]
                    _add("leak" if leak else "other", i, j, 1.0, "exact")

    # 2. Near-duplicates: sparse TF-IDF cosine in row chunks, filtered with numpy.
    near_i: list[np.ndarray] = []
    near_j: list[np.ndarray] = []
    near_s: list[np.ndarray] = []
    if n_docs >= 2 and near_threshold < 1.0:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000, sublinear_tf=True)
        try:
            X = vec.fit_transform(norm_texts)
        except ValueError:
            X = None
        if X is not None:
            XT = X.T.tocsr()
            for start in range(0, n_docs, chunk_size):
                end = min(n_docs, start + chunk_size)
                block = (X[start:end] @ XT).tocoo()
                rows = block.row.astype(np.int64) + start
                cols = block.col.astype(np.int64)
                keep = (block.data >= near_threshold) & (cols > rows)
                rows, cols, vals = rows[keep], cols[keep], block.data[keep]
                # Pairs inside one exact-duplicate group are already counted as exact.
                same_group = (group_codes[rows] >= 0) & (group_codes[rows] == group_codes[cols])
                near_i.append(rows[~same_group])
                near_j.append(cols[~same_group])
                near_s.append(vals[~same_group])

    ni = np.concatenate(near_i) if near_i else np.array([], dtype=np.int64)
    nj = np.concatenate(near_j) if near_j else np.array([], dtype=np.int64)
    ns = np.concatenate(near_s) if near_s else np.array([], dtype=float)
    near_conflict = y[ni] != y[nj]
    near_leak = (
        split_arr[ni] != split_arr[nj] if split_arr is not None else np.zeros(len(ni), dtype=bool)
    )
    n_near_pairs = len(ni)
    n_conflicts += int(near_conflict.sum())
    n_split_leaks += int(near_leak.sum())
    np.add.at(conflict_partner_counts, ni[near_conflict], 1)
    np.add.at(conflict_partner_counts, nj[near_conflict], 1)
    near_doc_mask = np.zeros(n_docs, dtype=bool)
    near_doc_mask[ni] = True
    near_doc_mask[nj] = True

    if n_near_pairs:
        # Highest-priority near pairs first: conflict, then split leak, then similarity.
        order = np.lexsort((-ns, ~near_leak, ~near_conflict))[: 3 * max_pairs]
        for k in order:
            bucket = "conflict" if near_conflict[k] else ("leak" if near_leak[k] else "other")
            _add(bucket, int(ni[k]), int(nj[k]), float(ns[k]), "near_duplicate")

    candidates = buckets["conflict"] + buckets["leak"] + buckets["other"]
    pair_rows = [
        _make_pair_row(i, j, sim, kind, texts, y, cls_labels, splits)
        for i, j, sim, kind in candidates
    ]
    pairs_df = pd.DataFrame(pair_rows, columns=_PAIR_COLUMNS)
    if not pairs_df.empty:
        # Positions -> the caller's index labels, so df.loc[pairs["doc_idx_a"]] works.
        pairs_df["doc_idx_a"] = dataset.index_labels(pairs_df["doc_idx_a"])
        pairs_df["doc_idx_b"] = dataset.index_labels(pairs_df["doc_idx_b"])
        pairs_df = (
            pairs_df.sort_values(
                ["label_conflict", "split_leak", "similarity"], ascending=[False, False, False]
            )
            .head(max_pairs)
            .reset_index(drop=True)
        )

    affected_docs = int((exact_doc_mask | near_doc_mask).sum())
    dup_doc_pct = affected_docs / max(n_docs, 1) * 100.0

    conflict_idx = np.flatnonzero(conflict_partner_counts)
    # Most-conflicted first, then in row order; doc_index holds the caller's index labels.
    conflict_idx = conflict_idx[np.lexsort((conflict_idx, -conflict_partner_counts[conflict_idx]))]
    conflicting_docs = pd.DataFrame(
        {
            "doc_index": dataset.index_labels(conflict_idx),
            "class_label": cls_labels.iloc[conflict_idx].to_numpy(),
            "n_conflicting_partners": conflict_partner_counts[conflict_idx],
            "snippet": [truncate_snippet(str(texts.iloc[i]), 150) for i in conflict_idx],
        }
    )

    summary_rows = [
        {"category": "Exact Duplicate Pairs", "count": n_exact_pairs},
        {"category": f"Near-Duplicate Pairs (≥{near_threshold:.2f})", "count": n_near_pairs},
        {"category": "Cross-Class Label Conflicts", "count": n_conflicts},
    ]
    if splits is not None:
        summary_rows.append({"category": "Cross-Split Leakage Pairs", "count": n_split_leaks})
    summary_df = pd.DataFrame(summary_rows)

    warnings: list[DiagnosticWarning] = []
    if flag_conflicts and n_conflicts > 0:
        warnings.append(
            DiagnosticWarning(
                severity="critical",
                category="Contradictory Duplicate Labels",
                message=(
                    f"Found {n_conflicts:,} exact/near-duplicate pairs with OPPOSITE class labels, "
                    f"involving {len(conflicting_docs):,} documents. These create irreducible label "
                    "noise; review them in .extras['conflicting_docs']."
                ),
                evidence={
                    "n_label_conflicts": n_conflicts,
                    "n_conflicting_docs": len(conflicting_docs),
                },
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

    total_pairs = n_exact_pairs + n_near_pairs
    chart = build_duplicates_chart(summary_df=summary_df)
    extras: dict[str, pd.DataFrame] = {"summary": summary_df}
    if flag_conflicts:
        extras["conflicting_docs"] = conflicting_docs

    shown_note = (
        f" Listing the top {len(pairs_df):,} of {total_pairs:,} pairs (raise max_pairs to see more)."
        if total_pairs > len(pairs_df)
        else ""
    )
    return DiagnosticResult(
        name="duplicates",
        title="Duplicate, Near-Duplicate & Leakage Audit",
        chart=chart,
        data=pairs_df,
        metrics={
            "exact_pairs": n_exact_pairs,
            "near_duplicate_pairs": n_near_pairs,
            "label_conflicts": n_conflicts,
            "conflicting_docs": len(conflicting_docs),
            "split_leak_pairs": n_split_leaks,
            "affected_doc_pct": round(dup_doc_pct, 2),
        },
        warnings=warnings,
        extras=extras,
        description=(
            f"Looks for exact copy-paste duplicates and near-identical documents (at least "
            f"{near_threshold * 100:.0f}% similar). Pay special attention to red bars: identical texts "
            "with opposite labels confuse any model, and copies that appear in both training and test "
            "splits make test scores look higher than they really are." + shown_note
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
