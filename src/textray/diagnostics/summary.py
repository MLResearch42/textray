"""Corpus health overview, vocabulary overlap, and row-order drift diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from textray.core.result import DiagnosticResult, DiagnosticWarning
from textray.core.text_utils import tokenize_words
from textray.core.validation import ValidatedDataset
from textray.visuals.lexical_charts import build_summary_chart


def run_summary(
    dataset: ValidatedDataset,
    stopwords: frozenset[str],
    n_bins: int = 10,
) -> DiagnosticResult:
    """Compute corpus health statistics, vocabulary overlap, and row-order label drift."""
    texts = dataset.texts
    y = dataset.y
    n_total = len(texts)
    n_pos = int(y.sum())
    n_neg = int(n_total - n_pos)
    pos_rate = n_pos / max(n_total, 1)

    word_counts = np.array([len(t.split()) for t in texts], dtype=int)
    char_counts = np.array([len(t) for t in texts], dtype=int)
    n_empty = int((char_counts == 0).sum())
    n_very_short = int((word_counts < 5).sum())

    # Vocabulary overlap & hapax ratio
    pos_vocab: dict[str, int] = {}
    neg_vocab: dict[str, int] = {}
    for text, label in zip(texts, y, strict=False):
        target = pos_vocab if label == 1 else neg_vocab
        for tok in tokenize_words(text, stopwords=stopwords):
            target[tok] = target.get(tok, 0) + 1

    pos_set = set(pos_vocab)
    neg_set = set(neg_vocab)
    union_set = pos_set | neg_set
    inter_set = pos_set & neg_set
    vocab_jaccard = len(inter_set) / max(len(union_set), 1)

    total_counts: dict[str, int] = dict(pos_vocab)
    for k, v in neg_vocab.items():
        total_counts[k] = total_counts.get(k, 0) + v
    n_hapax = sum(1 for c in total_counts.values() if c == 1)
    hapax_ratio = n_hapax / max(len(total_counts), 1)

    # Row-order class drift across contiguous bins
    effective_bins = min(n_bins, max(2, n_total // 10))
    bin_idx = np.floor(np.linspace(0, effective_bins - 1e-9, n_total)).astype(int)
    drift_rows: list[dict[str, float | int | str]] = []
    contingency = np.zeros((effective_bins, 2), dtype=int)
    for b in range(effective_bins):
        mask = bin_idx == b
        b_pos = int(y[mask].sum())
        b_neg = int(mask.sum() - b_pos)
        contingency[b, 0] = b_pos
        contingency[b, 1] = b_neg
        drift_rows.append(
            {
                "row_bin": b + 1,
                "bin_label": f"Bin {b + 1}",
                "n_docs": int(mask.sum()),
                "pos_count": b_pos,
                "neg_count": b_neg,
                "pos_rate": b_pos / max(int(mask.sum()), 1),
            }
        )
    drift_df = pd.DataFrame(drift_rows)

    drift_p_value = 1.0
    max_rate_swing = float(drift_df["pos_rate"].max() - drift_df["pos_rate"].min())
    if (
        effective_bins >= 2
        and (contingency.sum(axis=1) > 0).all()
        and (contingency.sum(axis=0) > 0).all()
    ):
        try:
            _, drift_p_value, _, _ = chi2_contingency(contingency)
        except ValueError:
            drift_p_value = 1.0

    # Summary stats table
    pos_wc = word_counts[y == 1]
    neg_wc = word_counts[y == 0]
    summary_df = pd.DataFrame(
        [
            {
                "metric": "Total documents",
                "overall": n_total,
                dataset.pos_name: n_pos,
                dataset.neg_name: n_neg,
            },
            {
                "metric": "Class share (%)",
                "overall": 100.0,
                dataset.pos_name: round(pos_rate * 100, 1),
                dataset.neg_name: round((1 - pos_rate) * 100, 1),
            },
            {
                "metric": "Median word count",
                "overall": float(np.median(word_counts)),
                dataset.pos_name: float(np.median(pos_wc)),
                dataset.neg_name: float(np.median(neg_wc)),
            },
            {
                "metric": "Mean word count",
                "overall": round(float(np.mean(word_counts)), 1),
                dataset.pos_name: round(float(np.mean(pos_wc)), 1),
                dataset.neg_name: round(float(np.mean(neg_wc)), 1),
            },
            {
                "metric": "Empty documents",
                "overall": n_empty,
                dataset.pos_name: int((char_counts[y == 1] == 0).sum()),
                dataset.neg_name: int((char_counts[y == 0] == 0).sum()),
            },
            {
                "metric": "Short documents (<5 words)",
                "overall": n_very_short,
                dataset.pos_name: int((pos_wc < 5).sum()),
                dataset.neg_name: int((neg_wc < 5).sum()),
            },
            {
                "metric": "Unique vocabulary size",
                "overall": len(union_set),
                dataset.pos_name: len(pos_set),
                dataset.neg_name: len(neg_set),
            },
            {
                "metric": "Class-exclusive terms",
                "overall": len(union_set) - len(inter_set),
                dataset.pos_name: len(pos_set - neg_set),
                dataset.neg_name: len(neg_set - pos_set),
            },
        ]
    )

    warnings: list[DiagnosticWarning] = []
    minority_share = min(pos_rate, 1.0 - pos_rate)
    if minority_share < 0.10:
        warnings.append(
            DiagnosticWarning(
                severity="critical" if minority_share < 0.03 else "warning",
                category="Class Imbalance",
                message=(
                    f"Minority class accounts for only {minority_share * 100:.1f}% of documents "
                    f"({min(n_pos, n_neg):,} of {n_total:,})."
                ),
                evidence={"minority_share": round(minority_share, 4)},
            )
        )
    if dataset.n_missing_text > 0 or n_empty > 0:
        warnings.append(
            DiagnosticWarning(
                severity="warning",
                category="Empty/Missing Text",
                message=(
                    f"Found {n_empty:,} empty documents (including {dataset.n_missing_text:,} NaN values)."
                ),
                evidence={"n_empty": n_empty, "n_missing_text": dataset.n_missing_text},
            )
        )
    if drift_p_value < 0.005 and max_rate_swing >= 0.15:
        warnings.append(
            DiagnosticWarning(
                severity="warning",
                category="Row-Order Drift",
                message=(
                    f"Positive class rate varies by {max_rate_swing * 100:.1f} percentage points across "
                    f"row order (chi-square p={drift_p_value:.2e}). Verify the dataset is not sorted by "
                    "time, source, or label before splitting."
                ),
                evidence={
                    "max_rate_swing": round(max_rate_swing, 4),
                    "p_value": float(drift_p_value),
                },
            )
        )
    if vocab_jaccard < 0.15 and len(union_set) >= 50:
        warnings.append(
            DiagnosticWarning(
                severity="warning",
                category="Low Vocabulary Overlap",
                message=(
                    f"Jaccard vocabulary overlap between classes is very low ({vocab_jaccard:.2f}). "
                    "Classes may come from distinct domains, templates, or scraping pipelines."
                ),
                evidence={"vocab_jaccard": round(vocab_jaccard, 4)},
            )
        )

    chart = build_summary_chart(
        n_pos=n_pos,
        n_neg=n_neg,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        drift_df=drift_df,
        overall_pos_rate=pos_rate,
    )

    return DiagnosticResult(
        name="summary",
        title="Corpus Health & Class Balance Overview",
        chart=chart,
        data=summary_df,
        metrics={
            "n_docs": n_total,
            "positive_rate": round(pos_rate, 4),
            "vocab_size": len(union_set),
            "vocab_jaccard": round(vocab_jaccard, 4),
            "hapax_ratio": round(hapax_ratio, 4),
            "row_order_swing": round(max_rate_swing, 4),
        },
        warnings=warnings,
        extras={"row_order_drift": drift_df},
        description=(
            f"A quick health check of your dataset comparing '{dataset.pos_name}' and '{dataset.neg_name}'. "
            "The left chart shows how many documents are in each group. The right chart splits your rows "
            "from start to finish into equal chunks to check whether one group bunches up in part of the "
            "table—if the line jumps sharply up or down, your rows may be sorted by date or source instead of shuffled."
        ),
    )
