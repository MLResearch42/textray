"""Surface metadata canary, regex pattern/boundary audit, and shortcut ablation diagnostics."""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from textray.core.cv import (
    BaselineCache,
    CanaryResult,
    cached_metadata_canary,
    cached_text_baseline,
    oof_text_baseline,
)
from textray.core.result import DiagnosticResult, DiagnosticWarning, Severity
from textray.core.text_utils import ARTIFACT_PATTERNS, mask_terms_series, strip_dates
from textray.core.validation import ValidatedDataset
from textray.diagnostics.lexical import compute_dividing_terms_table
from textray.visuals.artifact_charts import (
    build_pattern_audit_chart,
    build_shortcut_ablation_chart,
    build_surface_audit_chart,
)

_PUNCT_RE = re.compile(r"[^\w\s]")
# A sentence = a run between . ! ? that contains at least one visible character.
_SENTENCE_RE = re.compile(r"[^.!?]*[^.!?\s][^.!?]*")
_DIGIT_RE = re.compile(r"\d")
_URL_RE = ARTIFACT_PATTERNS["urls"]
_EMAIL_RE = ARTIFACT_PATTERNS["emails"]

# Byte sets for the fast path on pure-ASCII documents (the common case). Counting with
# bytes.translate runs in C; the definitions match Python's str methods / re classes.
_ASCII = [chr(c) for c in range(128)]
_ASCII_UPPER = "".join(c for c in _ASCII if c.isupper()).encode()
_ASCII_ALPHA = "".join(c for c in _ASCII if c.isalpha()).encode()
_ASCII_DIGIT = "".join(c for c in _ASCII if c.isdigit()).encode()
_ASCII_SPACE = "".join(c for c in _ASCII if c.isspace()).encode()
_ASCII_PUNCT = "".join(c for c in _ASCII if not (c.isalnum() or c == "_" or c.isspace())).encode()


def _count_bytes(raw: bytes, chars: bytes) -> int:
    return len(raw) - len(raw.translate(None, chars))


def _char_counts(text: str) -> tuple[int, int, int, int, int, int]:
    """(visible, digits, upper, letters, punctuation, non_ascii) character counts."""
    if text.isascii():
        raw = text.encode("ascii")
        return (
            len(raw) - _count_bytes(raw, _ASCII_SPACE),
            _count_bytes(raw, _ASCII_DIGIT),
            _count_bytes(raw, _ASCII_UPPER),
            _count_bytes(raw, _ASCII_ALPHA),
            _count_bytes(raw, _ASCII_PUNCT),
            0,
        )
    return (
        sum(1 for c in text if not c.isspace()),
        len(_DIGIT_RE.findall(text)),
        sum(1 for c in text if c.isupper()),
        sum(1 for c in text if c.isalpha()),
        len(_PUNCT_RE.findall(text)),
        sum(1 for c in text if ord(c) > 127),
    )


def extract_surface_features(texts: pd.Series) -> pd.DataFrame:
    """Compute non-semantic structural & formatting features for every document."""
    s = texts.astype(str)
    counts = np.array([_char_counts(t) for t in s], dtype=float).reshape(-1, 6)
    n_visible, n_digits, n_upper, n_alpha, n_punct, n_non_ascii = counts.T
    n_chars = s.str.len().to_numpy(dtype=float)
    denom_chars = np.maximum(n_chars, 1.0)
    n_words = np.array([len(t.split()) for t in s], dtype=float)
    n_sents = s.str.count(_SENTENCE_RE.pattern).to_numpy(dtype=float)
    n_sents = np.where(n_chars > 0, np.maximum(n_sents, 1.0), 0.0)

    # URL/e-mail regexes are slow per character, so only run them where they can match.
    url_candidates = s.str.contains("://", regex=False) | s.str.contains("www.", regex=False)
    url_count = s.where(url_candidates, "").str.count(_URL_RE.pattern, flags=_URL_RE.flags)
    email_count = s.where(s.str.contains("@", regex=False), "").str.count(
        _EMAIL_RE.pattern, flags=_EMAIL_RE.flags
    )

    return pd.DataFrame(
        {
            "char_count": n_chars,
            "word_count": n_words,
            "sentence_count": n_sents,
            "avg_word_len": np.where(n_words > 0, n_visible / np.maximum(n_words, 1.0), 0.0),
            "digit_ratio": n_digits / denom_chars,
            "uppercase_ratio": n_upper / np.maximum(n_alpha, 1.0),
            "punctuation_ratio": n_punct / denom_chars,
            "newline_count": s.str.count("\n").to_numpy(dtype=float),
            "non_ascii_ratio": n_non_ascii / denom_chars,
            "url_email_count": (url_count + email_count).to_numpy(dtype=float),
        },
        index=texts.index,
    )


def compute_metadata_canary_auc(
    surface_df: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
) -> tuple[float, np.ndarray]:
    """Leak-free stratified CV ROC-AUC and mean coefficients of the metadata-only canary."""
    canary = cached_metadata_canary(None, surface_df, y, random_state=random_state)
    return canary.auc, canary.coefs


def _auc(y: np.ndarray, proba: np.ndarray) -> float:
    return float(roc_auc_score(y, proba))


def run_surface_audit(
    dataset: ValidatedDataset,
    surface_df: pd.DataFrame | None = None,
    random_state: int = 42,
    sample_n: int = 3000,
    cache: BaselineCache | None = None,
) -> DiagnosticResult:
    """Audit non-semantic structural features and train a metadata-only leakage canary."""
    feat_df = surface_df if surface_df is not None else extract_surface_features(dataset.texts)
    y = dataset.y

    canary: CanaryResult = cached_metadata_canary(cache, feat_df, y, random_state=random_state)
    canary_auc, mean_coefs = canary.auc, canary.coefs

    rows = []
    pos_mask = y == 1
    neg_mask = y == 0
    for col, coef in zip(feat_df.columns, mean_coefs, strict=False):
        pos_vals = feat_df.loc[pos_mask, col].to_numpy()
        neg_vals = feat_df.loc[neg_mask, col].to_numpy()
        pos_mean = float(np.mean(pos_vals))
        neg_mean = float(np.mean(neg_vals))
        pooled_std = float(np.sqrt(0.5 * (np.var(pos_vals) + np.var(neg_vals))))
        cohens_d = (pos_mean - neg_mean) / pooled_std if pooled_std > 1e-12 else 0.0
        rows.append(
            {
                "feature": col,
                "pos_mean": round(pos_mean, 4),
                "neg_mean": round(neg_mean, 4),
                "pos_median": round(float(np.median(pos_vals)), 4),
                "neg_median": round(float(np.median(neg_vals)), 4),
                "cohens_d": round(cohens_d, 3),
                "canary_weight": round(float(coef), 4),
                "abs_effect": round(abs(cohens_d), 3),
            }
        )

    summary_df = (
        pd.DataFrame(rows).sort_values("abs_effect", ascending=False).reset_index(drop=True)
    )

    warnings: list[DiagnosticWarning] = []
    if canary_auc >= 0.70:
        sev: Severity = "critical" if canary_auc >= 0.80 else "warning"
        top_feats = summary_df.head(3)["feature"].tolist()
        warnings.append(
            DiagnosticWarning(
                severity=sev,
                category="Metadata-Only Leakage Canary",
                message=(
                    f"A classifier using ONLY non-semantic surface features (no words) achieved "
                    f"ROC-AUC = {canary_auc:.3f}. Top structural drivers: {', '.join(top_feats)}."
                ),
                evidence={"metadata_canary_auc": round(canary_auc, 4), "top_features": top_feats},
            )
        )

    # Sample document-level feature frame for distribution plots
    doc_feat_df = feat_df.copy()
    doc_feat_df["class_label"] = dataset.class_labels.values
    if len(doc_feat_df) > sample_n:
        doc_feat_df = doc_feat_df.sample(n=sample_n, random_state=random_state)

    top_dist_features = summary_df.head(4)["feature"].tolist()
    chart = build_surface_audit_chart(
        summary_df=summary_df,
        doc_feat_df=doc_feat_df,
        top_features=top_dist_features,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        canary_auc=canary_auc,
    )

    return DiagnosticResult(
        name="surface_audit",
        title="Surface & Metadata Leakage Audit (Non-Semantic Canary)",
        chart=chart,
        data=summary_df,
        metrics={
            "metadata_canary_auc": round(canary_auc, 4),
            "top_structural_feature": str(summary_df.iloc[0]["feature"]),
            "top_cohens_d": float(summary_df.iloc[0]["cohens_d"]),
        },
        warnings=warnings,
        extras={"document_features": feat_df},
        description=(
            "Tests whether a model can guess the label without reading any words—using only surface "
            "clues like document length, how many numbers appear, uppercase letters, or punctuation. "
            "The top bars show which clues differ most between groups; the bottom box plots show the "
            "spread of the top 4 clues. If the 'canary' score is high (above 0.70), formatting alone may be giving the answer away."
        ),
    )


def run_pattern_audit(
    dataset: ValidatedDataset,
    boundary_tokens: int = 5,
    stopwords: frozenset[str] = frozenset(),
) -> DiagnosticResult:
    """Scan spurious regex patterns (dates, page numbers, IDs) and header/footer boundaries."""
    texts = dataset.texts
    y = dataset.y
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = max(int(pos_mask.sum()), 1)
    n_neg = max(int(neg_mask.sum()), 1)

    pattern_rows = []
    for name, pat in ARTIFACT_PATTERNS.items():
        has_pat = texts.str.contains(pat, regex=True).to_numpy()
        pos_pct = float(has_pat[pos_mask].sum()) / n_pos * 100.0
        neg_pct = float(has_pat[neg_mask].sum()) / n_neg * 100.0
        gap = pos_pct - neg_pct
        pattern_rows.append(
            {
                "pattern": name,
                "pos_pct": round(pos_pct, 2),
                "neg_pct": round(neg_pct, 2),
                "pct_gap": round(gap, 2),
                "abs_gap": round(abs(gap), 2),
                "total_matches": int(has_pat.sum()),
            }
        )

    pattern_df = (
        pd.DataFrame(pattern_rows).sort_values("abs_gap", ascending=False).reset_index(drop=True)
    )

    # Header (first N tokens) and Footer (last N tokens) boundary comparison
    headers = texts.apply(lambda s: " ".join(s.split()[:boundary_tokens]))
    footers = texts.apply(lambda s: " ".join(s.split()[-boundary_tokens:]))

    header_terms = compute_dividing_terms_table(
        headers,
        y,
        dataset.pos_name,
        dataset.neg_name,
        ngram_range=(1, 2),
        metric="log_odds",
        stopwords=stopwords,
        min_df=2,
    )
    footer_terms = compute_dividing_terms_table(
        footers,
        y,
        dataset.pos_name,
        dataset.neg_name,
        ngram_range=(1, 2),
        metric="log_odds",
        stopwords=stopwords,
        min_df=2,
    )

    warnings: list[DiagnosticWarning] = []
    leaky_patterns = pattern_df[pattern_df["abs_gap"] >= 20.0]
    for _, row in leaky_patterns.head(4).iterrows():
        sev: Severity = "critical" if float(row["abs_gap"]) >= 35.0 else "warning"
        warnings.append(
            DiagnosticWarning(
                severity=sev,
                category="Pattern Artifact Imbalance",
                message=(
                    f"Pattern '{row['pattern']}' appears in {row['pos_pct']:.1f}% of {dataset.pos_name} "
                    f"vs {row['neg_pct']:.1f}% of {dataset.neg_name} docs ({row['pct_gap']:+.1f}pp gap)."
                ),
                evidence={
                    "pattern": str(row["pattern"]),
                    "pos_pct": float(row["pos_pct"]),
                    "neg_pct": float(row["neg_pct"]),
                },
            )
        )

    for b_label, b_df in [("Header", header_terms), ("Footer", footer_terms)]:
        if not b_df.empty:
            extreme = b_df[b_df["doc_pct_gap"].abs() >= 30.0]
            if not extreme.empty:
                top_terms = extreme.head(4)["term"].tolist()
                warnings.append(
                    DiagnosticWarning(
                        severity="warning",
                        category=f"{b_label} Boilerplate Leakage",
                        message=(
                            f"Strong class-skewed tokens found in document {b_label.lower()}s "
                            f"(first/last {boundary_tokens} tokens): {', '.join(repr(t) for t in top_terms)}."
                        ),
                        evidence={"location": b_label.lower(), "terms": top_terms},
                    )
                )

    chart = build_pattern_audit_chart(
        pattern_df=pattern_df,
        header_df=header_terms,
        footer_df=footer_terms,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        boundary_tokens=boundary_tokens,
    )

    return DiagnosticResult(
        name="pattern_audit",
        title="Pattern & Positional Boundary Audit (Dates, Numbers, Headers & Footers)",
        chart=chart,
        data=pattern_df,
        metrics={
            "max_pattern_gap_pp": float(pattern_df.iloc[0]["abs_gap"])
            if not pattern_df.empty
            else 0.0,
            "top_skewed_pattern": str(pattern_df.iloc[0]["pattern"])
            if not pattern_df.empty
            else "n/a",
            "flagged_patterns": len(leaky_patterns),
        },
        warnings=warnings,
        extras={"header_terms": header_terms.head(40), "footer_terms": footer_terms.head(40)},
        description=(
            "Counts how often non-content patterns—such as dates, years, page numbers, ticket codes, "
            "links, or bracketed tags—show up in each group. The two smaller charts underneath zoom in "
            f"on just the first {boundary_tokens} words (headers) and last {boundary_tokens} words "
            "(footers) of every document to catch copy-pasted boilerplate."
        ),
    )


def run_shortcut_ablation(
    dataset: ValidatedDataset,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    top_k_terms: int = 10,
    boundary_tokens: int = 5,
    surface_df: pd.DataFrame | None = None,
    random_state: int = 42,
    cache: BaselineCache | None = None,
) -> DiagnosticResult:
    """Measure CV ROC-AUC sensitivity when masking dates, digits, headers/footers, and top-K terms."""
    texts = dataset.texts
    y = dataset.y

    def _cv_text_auc(variant: pd.Series, mask_top_k_in_fold: int = 0) -> float:
        return _auc(
            y,
            oof_text_baseline(
                variant,
                y,
                stopwords,
                mask_top_k_in_fold=mask_top_k_in_fold,
                random_state=random_state,
            ),
        )

    base_auc = _auc(y, cached_text_baseline(cache, texts, y, stopwords, random_state=random_state))
    no_dates_auc = _cv_text_auc(strip_dates(texts))
    no_digits_auc = _cv_text_auc(texts.str.replace(r"\d+", " ", regex=True))

    def _strip_boundaries(s: str) -> str:
        toks = s.split()
        if len(toks) <= 2 * boundary_tokens:
            return s
        return " ".join(toks[boundary_tokens:-boundary_tokens])

    no_bounds = texts.apply(_strip_boundaries)
    no_bounds_auc = _cv_text_auc(no_bounds)
    no_topk_auc = _cv_text_auc(texts, mask_top_k_in_fold=top_k_terms)

    feat_df = surface_df if surface_df is not None else extract_surface_features(texts)
    meta_auc = cached_metadata_canary(cache, feat_df, y, random_state=random_state).auc

    scenarios: list[dict[str, object]] = [
        {
            "scenario": "Full Text (Baseline)",
            "roc_auc": round(base_auc, 4),
            "delta_auc": 0.0,
            "kind": "baseline",
        },
        {
            "scenario": "Without Dates / Months / Years",
            "roc_auc": round(no_dates_auc, 4),
            "delta_auc": round(no_dates_auc - base_auc, 4),
            "kind": "ablation",
        },
        {
            "scenario": "Without Digits / Numbers",
            "roc_auc": round(no_digits_auc, 4),
            "delta_auc": round(no_digits_auc - base_auc, 4),
            "kind": "ablation",
        },
        {
            "scenario": f"Without First/Last {boundary_tokens} Tokens",
            "roc_auc": round(no_bounds_auc, 4),
            "delta_auc": round(no_bounds_auc - base_auc, 4),
            "kind": "ablation",
        },
        {
            "scenario": f"Without Top-{top_k_terms} Predictive Terms",
            "roc_auc": round(no_topk_auc, 4),
            "delta_auc": round(no_topk_auc - base_auc, 4),
            "kind": "ablation",
        },
    ]

    if exclude_terms:
        masked = mask_terms_series(texts, exclude_terms)
        masked_auc = _cv_text_auc(masked)
        scenarios.append(
            {
                "scenario": "Without Custom exclude_terms",
                "roc_auc": round(masked_auc, 4),
                "delta_auc": round(masked_auc - base_auc, 4),
                "kind": "ablation",
            }
        )

    scenarios.append(
        {
            "scenario": "Metadata-Only Canary (No Words)",
            "roc_auc": round(meta_auc, 4),
            "delta_auc": round(meta_auc - base_auc, 4),
            "kind": "canary",
        }
    )

    ablation_df = pd.DataFrame(scenarios)
    warnings: list[DiagnosticWarning] = []
    ablation_only = ablation_df[ablation_df["kind"] == "ablation"]
    if not ablation_only.empty:
        worst_idx = ablation_only["delta_auc"].idxmin()
        worst_row = ablation_df.loc[worst_idx]
        if float(worst_row["delta_auc"]) <= -0.05:
            warnings.append(
                DiagnosticWarning(
                    severity="warning" if float(worst_row["delta_auc"]) > -0.12 else "critical",
                    category="Shortcut Sensitivity",
                    message=(
                        f"'{worst_row['scenario']}' dropped baseline CV ROC-AUC by "
                        f"{abs(float(worst_row['delta_auc'])):.3f} (from {base_auc:.3f} to {float(worst_row['roc_auc']):.3f})."
                    ),
                    evidence={
                        "scenario": str(worst_row["scenario"]),
                        "delta_auc": float(worst_row["delta_auc"]),
                    },
                )
            )

    chart = build_shortcut_ablation_chart(ablation_df=ablation_df, base_auc=base_auc)

    return DiagnosticResult(
        name="shortcut_ablation",
        title="Shortcut Sensitivity & Feature-Masking Ablation",
        chart=chart,
        data=ablation_df,
        metrics={
            "baseline_auc": round(base_auc, 4),
            "no_dates_delta": round(no_dates_auc - base_auc, 4),
            "no_topk_delta": round(no_topk_auc - base_auc, 4),
            "metadata_canary_auc": round(meta_auc, 4),
        },
        warnings=warnings,
        description=(
            "Plays a 'what if we hide the clues?' test. We score a simple text model on the full text, "
            "then re-score it after erasing dates, numbers, the first/last few words, or the top keywords. "
            "A sharp score drop means the model was leaning heavily on that shortcut instead of reading the full message."
        ),
    )
