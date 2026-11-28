"""Surface metadata canary, regex pattern/boundary audit, and shortcut ablation diagnostics."""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from textray.core.result import DiagnosticResult, DiagnosticWarning, Severity
from textray.core.text_utils import ARTIFACT_PATTERNS, mask_terms_series
from textray.core.validation import ValidatedDataset
from textray.diagnostics.lexical import compute_dividing_terms_table
from textray.visuals.artifact_charts import (
    build_pattern_audit_chart,
    build_shortcut_ablation_chart,
    build_surface_audit_chart,
)

_PUNCT_RE = re.compile(r"[^\w\s]")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_DIGIT_RE = re.compile(r"\d")
_DATE_STRIP_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"(?:19|20)\d{2}|\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b",
    re.IGNORECASE,
)


def extract_surface_features(texts: pd.Series) -> pd.DataFrame:
    """Compute non-semantic structural & formatting features for every document."""
    rows: list[dict[str, float]] = []
    for raw in texts:
        text = str(raw)
        n_chars = len(text)
        denom_chars = max(n_chars, 1)
        words = text.split()
        n_words = len(words)
        denom_words = max(n_words, 1)
        n_sents = (
            max(1, len([s for s in _SENT_SPLIT_RE.split(text) if s.strip()])) if n_chars else 0
        )
        avg_word_len = sum(len(w) for w in words) / denom_words if n_words else 0.0
        n_digits = len(_DIGIT_RE.findall(text))
        n_upper = sum(1 for c in text if c.isupper())
        n_alpha = max(sum(1 for c in text if c.isalpha()), 1)
        n_punct = len(_PUNCT_RE.findall(text))
        n_newlines = text.count("\n")
        n_non_ascii = sum(1 for c in text if ord(c) > 127)
        n_url_email = len(ARTIFACT_PATTERNS["urls"].findall(text)) + len(
            ARTIFACT_PATTERNS["emails"].findall(text)
        )
        rows.append(
            {
                "char_count": float(n_chars),
                "word_count": float(n_words),
                "sentence_count": float(n_sents),
                "avg_word_len": float(avg_word_len),
                "digit_ratio": n_digits / denom_chars,
                "uppercase_ratio": n_upper / n_alpha,
                "punctuation_ratio": n_punct / denom_chars,
                "newline_count": float(n_newlines),
                "non_ascii_ratio": n_non_ascii / denom_chars,
                "url_email_count": float(n_url_email),
            }
        )
    return pd.DataFrame(rows, index=texts.index)


def _safe_cv_splits(y: np.ndarray, max_splits: int = 5) -> int:
    min_class = int(min((y == 1).sum(), (y == 0).sum()))
    return max(2, min(max_splits, min_class))


def compute_metadata_canary_auc(
    surface_df: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
) -> tuple[float, np.ndarray]:
    """Run leak-free stratified CV of a metadata-only LogisticRegression canary."""
    X = surface_df.to_numpy(dtype=float)
    n_splits = _safe_cv_splits(y)
    if len(y) < 4 or min((y == 1).sum(), (y == 0).sum()) < 2:
        return 0.5, np.zeros(X.shape[1])

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y), dtype=float)
    coefs = np.zeros(X.shape[1], dtype=float)

    for tr, va in cv.split(X, y):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)),
            ]
        )
        pipe.fit(X[tr], y[tr])
        oof[va] = pipe.predict_proba(X[va])[:, 1]
        coefs += pipe.named_steps["clf"].coef_[0] / n_splits

    auc = float(roc_auc_score(y, oof))
    return auc, coefs


def run_surface_audit(
    dataset: ValidatedDataset,
    surface_df: pd.DataFrame | None = None,
    random_state: int = 42,
    sample_n: int = 3000,
) -> DiagnosticResult:
    """Audit non-semantic structural features and train a metadata-only leakage canary."""
    feat_df = surface_df if surface_df is not None else extract_surface_features(dataset.texts)
    y = dataset.y

    canary_auc, mean_coefs = compute_metadata_canary_auc(feat_df, y, random_state=random_state)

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
            "Tests whether purely structural signals (length, digits, casing, punctuation) predict the label."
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
            "Compares hit rates of common non-semantic artifact patterns and inspects document "
            f"headers (first {boundary_tokens} tokens) and footers (last {boundary_tokens} tokens)."
        ),
    )


def _cv_text_auc(
    texts: pd.Series,
    y: np.ndarray,
    stopwords: frozenset[str],
    random_state: int = 42,
    mask_top_k_in_fold: int = 0,
) -> float:
    """Leak-free stratified CV ROC-AUC of TF-IDF + LogisticRegression."""
    if len(y) < 4 or min((y == 1).sum(), (y == 0).sum()) < 2:
        return 0.5

    n_splits = _safe_cv_splits(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    stop_list = sorted(stopwords) if stopwords else None
    oof = np.zeros(len(y), dtype=float)
    text_arr = texts.to_numpy()

    for tr, va in cv.split(text_arr, y):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words=stop_list,
            min_df=2 if len(tr) >= 15 else 1,
            max_features=8000,
        )
        try:
            X_tr = vec.fit_transform(text_arr[tr])
            X_va = vec.transform(text_arr[va])
        except ValueError:
            oof[va] = 0.5
            continue

        if mask_top_k_in_fold > 0 and X_tr.shape[1] > mask_top_k_in_fold:
            probe = LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)
            probe.fit(X_tr, y[tr])
            top_idx = np.argsort(np.abs(probe.coef_[0]))[::-1][:mask_top_k_in_fold]
            keep_mask = np.ones(X_tr.shape[1], dtype=bool)
            keep_mask[top_idx] = False
            X_tr = X_tr[:, keep_mask]
            X_va = X_va[:, keep_mask]

        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=random_state)
        clf.fit(X_tr, y[tr])
        oof[va] = clf.predict_proba(X_va)[:, 1]

    return float(roc_auc_score(y, oof))


def run_shortcut_ablation(
    dataset: ValidatedDataset,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    top_k_terms: int = 10,
    boundary_tokens: int = 5,
    surface_df: pd.DataFrame | None = None,
    random_state: int = 42,
) -> DiagnosticResult:
    """Measure CV ROC-AUC sensitivity when masking dates, digits, headers/footers, and top-K terms."""
    texts = dataset.texts
    y = dataset.y

    base_auc = _cv_text_auc(texts, y, stopwords=stopwords, random_state=random_state)

    no_dates = texts.str.replace(_DATE_STRIP_RE, " ", regex=True)
    no_dates_auc = _cv_text_auc(no_dates, y, stopwords=stopwords, random_state=random_state)

    no_digits = texts.str.replace(r"\d+", " ", regex=True)
    no_digits_auc = _cv_text_auc(no_digits, y, stopwords=stopwords, random_state=random_state)

    def _strip_boundaries(s: str) -> str:
        toks = s.split()
        if len(toks) <= 2 * boundary_tokens:
            return s
        return " ".join(toks[boundary_tokens:-boundary_tokens])

    no_bounds = texts.apply(_strip_boundaries)
    no_bounds_auc = _cv_text_auc(no_bounds, y, stopwords=stopwords, random_state=random_state)

    no_topk_auc = _cv_text_auc(
        texts,
        y,
        stopwords=stopwords,
        random_state=random_state,
        mask_top_k_in_fold=top_k_terms,
    )

    feat_df = surface_df if surface_df is not None else extract_surface_features(texts)
    meta_auc, _ = compute_metadata_canary_auc(feat_df, y, random_state=random_state)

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
        masked_auc = _cv_text_auc(masked, y, stopwords=stopwords, random_state=random_state)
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
            "Quantifies how strongly a cross-validated text classifier relies on dates, digits, "
            "header/footer tokens, or a handful of narrow keywords."
        ),
    )
