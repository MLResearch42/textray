"""Lexical, n-gram, KWIC, and Yellowbrick-inspired text diagnostics."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from textray.core.result import DiagnosticResult, DiagnosticWarning
from textray.core.text_utils import (
    ARTIFACT_PATTERNS,
    VECTORIZER_TOKEN_PATTERN,
    mask_terms_series,
    truncate_snippet,
)
from textray.core.validation import ValidatedDataset
from textray.visuals.lexical_charts import (
    build_dispersion_chart,
    build_dividing_terms_chart,
    build_term_frequency_chart,
    build_word_correlation_chart,
)

DividingMetric = Literal["log_odds", "tfidf", "counts", "chi2", "pmi"]


def compute_dividing_terms_table(
    texts: pd.Series,
    y: np.ndarray,
    pos_name: str,
    neg_name: str,
    ngram_range: tuple[int, int] = (1, 1),
    metric: DividingMetric = "log_odds",
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    min_df: int = 2,
    max_features: int = 8000,
    prior_alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute signed class-discriminative scores for every n-gram in ``ngram_range``."""
    cleaned = mask_terms_series(texts, exclude_terms)
    stop_list = sorted(stopwords) if stopwords else None
    effective_min_df = min_df if len(cleaned) >= 10 else 1

    cv = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_list,
        min_df=effective_min_df,
        max_features=max_features,
        token_pattern=VECTORIZER_TOKEN_PATTERN,
    )
    try:
        X_counts = cv.fit_transform(cleaned)
    except ValueError:
        return pd.DataFrame(
            columns=[
                "term",
                "ngram",
                "score",
                "log_odds_z",
                "tfidf_diff",
                "count_diff",
                "chi2_signed",
                "pmi_diff",
                "pos_count",
                "neg_count",
                "total_count",
                "pos_doc_pct",
                "neg_doc_pct",
                "doc_pct_gap",
                "dominant_class",
                "example_snippet",
            ]
        )

    vocab = cv.get_feature_names_out()
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos_docs = max(int(pos_mask.sum()), 1)
    n_neg_docs = max(int(neg_mask.sum()), 1)

    X_pos = X_counts[pos_mask]
    X_neg = X_counts[neg_mask]

    pos_counts = np.asarray(X_pos.sum(axis=0)).ravel().astype(float)
    neg_counts = np.asarray(X_neg.sum(axis=0)).ravel().astype(float)
    total_counts = pos_counts + neg_counts

    pos_doc_freq = np.asarray((X_pos > 0).sum(axis=0)).ravel().astype(float)
    neg_doc_freq = np.asarray((X_neg > 0).sum(axis=0)).ravel().astype(float)
    pos_doc_pct = pos_doc_freq / n_pos_docs * 100.0
    neg_doc_pct = neg_doc_freq / n_neg_docs * 100.0
    doc_pct_gap = pos_doc_pct - neg_doc_pct

    # 1. Monroe et al. (2008) Log-Odds Ratio with Informative Dirichlet Prior
    n_pos_tok = pos_counts.sum()
    n_neg_tok = neg_counts.sum()
    alpha_vec = prior_alpha * total_counts + 1e-6
    alpha_0 = alpha_vec.sum()

    num_pos = pos_counts + alpha_vec
    den_pos = np.maximum(n_pos_tok + alpha_0 - num_pos, 1e-9)
    num_neg = neg_counts + alpha_vec
    den_neg = np.maximum(n_neg_tok + alpha_0 - num_neg, 1e-9)

    delta = np.log(num_pos / den_pos) - np.log(num_neg / den_neg)
    variance = (1.0 / num_pos) + (1.0 / num_neg)
    log_odds_z = delta / np.sqrt(variance)

    # 2. Mean TF-IDF difference. Built from the same count matrix, so n-grams that span a
    # removed stopword (e.g. "urgent [the] outage") get the same tokens as the counts above.
    X_tfidf = TfidfTransformer().fit_transform(X_counts)
    pos_tfidf = np.asarray(X_tfidf[pos_mask].mean(axis=0)).ravel()
    neg_tfidf = np.asarray(X_tfidf[neg_mask].mean(axis=0)).ravel()
    tfidf_diff = pos_tfidf - neg_tfidf

    # 3. Normalized count rate difference (per 1,000 tokens)
    pos_rate_k = pos_counts / max(n_pos_tok, 1.0) * 1000.0
    neg_rate_k = neg_counts / max(n_neg_tok, 1.0) * 1000.0
    count_diff = pos_rate_k - neg_rate_k

    # 4. Signed Chi-squared on 2x2 document presence table
    a = pos_doc_freq
    b = neg_doc_freq
    c = n_pos_docs - a
    d = n_neg_docs - b
    n_all = float(n_pos_docs + n_neg_docs)
    denom = np.maximum((a + b) * (c + d) * (a + c) * (b + d), 1e-9)
    chi2_raw = n_all * np.square(a * d - b * c) / denom
    chi2_signed = np.sign(a * d - b * c) * chi2_raw

    # 5. PMI difference (smoothed)
    p_w_pos = (pos_counts + 0.5) / (n_pos_tok + 0.5 * len(vocab))
    p_w_neg = (neg_counts + 0.5) / (n_neg_tok + 0.5 * len(vocab))
    pmi_diff = np.log2(p_w_pos / p_w_neg)

    score_map = {
        "log_odds": log_odds_z,
        "tfidf": tfidf_diff,
        "counts": count_diff,
        "chi2": chi2_signed,
        "pmi": pmi_diff,
    }
    if metric not in score_map:
        raise ValueError(f"Unsupported metric '{metric}'. Choose from {sorted(score_map)}.")
    score = score_map[metric]

    # Sample one illustrative snippet per top term (lazy on top 120 terms by abs score for speed)
    snippets = [""] * len(vocab)
    top_idx = np.argsort(np.abs(score))[::-1][:120]
    X_csc = X_counts.tocsc()
    for idx in top_idx:
        col_rows = X_csc.indices[X_csc.indptr[idx] : X_csc.indptr[idx + 1]]
        if len(col_rows) == 0:
            continue
        target_y = 1 if score[idx] >= 0 else 0
        matching = [r for r in col_rows if y[r] == target_y]
        chosen = matching[0] if matching else col_rows[0]
        snippets[idx] = truncate_snippet(str(texts.iloc[chosen]), max_chars=150)

    df_out = pd.DataFrame(
        {
            "term": vocab,
            "ngram": ngram_range[0],
            "score": score,
            "log_odds_z": log_odds_z,
            "tfidf_diff": tfidf_diff,
            "count_diff": count_diff,
            "chi2_signed": chi2_signed,
            "pmi_diff": pmi_diff,
            "pos_count": pos_counts.astype(int),
            "neg_count": neg_counts.astype(int),
            "total_count": total_counts.astype(int),
            "pos_doc_pct": np.round(pos_doc_pct, 2),
            "neg_doc_pct": np.round(neg_doc_pct, 2),
            "doc_pct_gap": np.round(doc_pct_gap, 2),
            "dominant_class": np.where(score >= 0, pos_name, neg_name),
            "example_snippet": snippets,
        }
    )
    return df_out.sort_values("score", ascending=False).reset_index(drop=True)


def run_dividing_terms(
    dataset: ValidatedDataset,
    ngrams: Sequence[int] = (1, 2, 3),
    metric: DividingMetric = "log_odds",
    top_n: int = 20,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    view: Literal["bars", "scatter", "both"] = "bars",
    min_df: int = 2,
) -> DiagnosticResult:
    """Identify and visualize the most class-distinctive unigrams, bigrams, and trigrams."""
    if not ngrams:
        raise ValueError("ngrams must contain at least one integer (e.g. (1, 2, 3)).")

    tables: list[pd.DataFrame] = []
    per_ngram_top: dict[int, pd.DataFrame] = {}

    for n in ngrams:
        tbl = compute_dividing_terms_table(
            texts=dataset.texts,
            y=dataset.y,
            pos_name=dataset.pos_name,
            neg_name=dataset.neg_name,
            ngram_range=(n, n),
            metric=metric,
            stopwords=stopwords,
            exclude_terms=exclude_terms,
            min_df=min_df,
        )
        if tbl.empty:
            continue
        tables.append(tbl)
        top_pos = tbl[tbl["score"] > 0].head(top_n)
        top_neg = tbl[tbl["score"] < 0].tail(top_n).sort_values("score", ascending=True)
        per_ngram_top[n] = pd.concat([top_pos, top_neg], ignore_index=True)

    full_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    # Check if top unigrams/bigrams match artifact patterns (months, years, page numbers)
    warnings: list[DiagnosticWarning] = []
    if not full_df.empty:
        top_extreme = pd.concat(
            [
                full_df[full_df["score"] > 0].nlargest(10, "score"),
                full_df[full_df["score"] < 0].nsmallest(10, "score"),
            ]
        )
        flagged_date_terms: list[str] = []
        flagged_boilerplate: list[str] = []
        for _, row in top_extreme.iterrows():
            term_str = str(row["term"])
            if ARTIFACT_PATTERNS["months"].search(term_str) or ARTIFACT_PATTERNS["years"].search(
                term_str
            ):
                flagged_date_terms.append(term_str)
            if (
                ARTIFACT_PATTERNS["page_numbers"].search(term_str)
                or abs(float(row["doc_pct_gap"])) >= 45.0
            ):
                flagged_boilerplate.append(term_str)

        if flagged_date_terms:
            uniq = sorted(set(flagged_date_terms))[:6]
            warnings.append(
                DiagnosticWarning(
                    severity="critical",
                    category="Potential Date Leakage",
                    message=(
                        f"Date/time tokens appear among the strongest class-dividing terms: "
                        f"{', '.join(repr(t) for t in uniq)}. Inspect with .context() or mask via exclude_terms."
                    ),
                    evidence={"terms": uniq},
                )
            )
        if flagged_boilerplate:
            uniq_bp = sorted(set(flagged_boilerplate))[:6]
            warnings.append(
                DiagnosticWarning(
                    severity="warning",
                    category="Dominant Term Imbalance",
                    message=(
                        f"High document-frequency gap (>45pp) or boilerplate terms detected: "
                        f"{', '.join(repr(t) for t in uniq_bp)}."
                    ),
                    evidence={"terms": uniq_bp},
                )
            )

    chart = build_dividing_terms_chart(
        per_ngram_top=per_ngram_top,
        full_df=full_df,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        metric=metric,
        view=view,
    )

    top_pos_term = str(full_df.iloc[0]["term"]) if not full_df.empty else "n/a"
    top_neg_term = str(full_df.iloc[-1]["term"]) if not full_df.empty else "n/a"

    return DiagnosticResult(
        name="dividing_terms",
        title="Class-Dividing Terms (Unigrams, Bigrams & Trigrams)",
        chart=chart,
        data=full_df,
        metrics={
            "metric": metric,
            "terms_evaluated": len(full_df),
            f"top_{dataset.pos_name}_term": top_pos_term,
            f"top_{dataset.neg_name}_term": top_neg_term,
        },
        warnings=warnings,
        description=(
            f"Shows the words and short phrases (1, 2, or 3 words long) that stand out most in "
            f"'{dataset.pos_name}' compared to '{dataset.neg_name}' (scored using '{metric}'). "
            f"Bars pointing right show up much more in '{dataset.pos_name}'; bars pointing left show up "
            f"much more in '{dataset.neg_name}'. In the scatter plot, dots near the top or bottom are "
            "the strongest clues—hover over any bar or dot to read an example and spot surprise giveaways "
            "like dates, page numbers, or headers."
        ),
    )


def run_term_frequency(
    dataset: ValidatedDataset,
    top_n: int = 30,
    by_class: bool = True,
    compare_stopwords: bool = False,
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
) -> DiagnosticResult:
    """Yellowbrick FreqDistVisualizer equivalent: corpus token frequency distribution."""
    cleaned = mask_terms_series(dataset.texts, exclude_terms)
    y = dataset.y

    def _freq_table(stop_words_set: frozenset[str], stage: str) -> pd.DataFrame:
        cv = CountVectorizer(
            stop_words=sorted(stop_words_set) if stop_words_set else None,
            token_pattern=VECTORIZER_TOKEN_PATTERN,
            max_features=10000,
        )
        try:
            X = cv.fit_transform(cleaned)
        except ValueError:
            return pd.DataFrame(
                columns=["term", "total_count", "pos_count", "neg_count", "doc_pct", "stage"]
            )
        vocab = cv.get_feature_names_out()
        pos_c = np.asarray(X[y == 1].sum(axis=0)).ravel().astype(int)
        neg_c = np.asarray(X[y == 0].sum(axis=0)).ravel().astype(int)
        tot_c = pos_c + neg_c
        doc_pct = np.asarray((X > 0).sum(axis=0)).ravel() / max(len(cleaned), 1) * 100.0
        order = np.argsort(tot_c)[::-1][:top_n]
        return pd.DataFrame(
            {
                "term": vocab[order],
                "total_count": tot_c[order],
                "pos_count": pos_c[order],
                "neg_count": neg_c[order],
                "doc_pct": np.round(doc_pct[order], 2),
                "stage": stage,
            }
        )

    filtered_df = _freq_table(stopwords, "Stopwords Removed")
    if compare_stopwords and stopwords:
        raw_df = _freq_table(frozenset(), "Raw Tokens")
        data_df = pd.concat([raw_df, filtered_df], ignore_index=True)
    else:
        data_df = filtered_df

    chart = build_term_frequency_chart(
        data_df=data_df,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        by_class=by_class,
        compare_stopwords=bool(compare_stopwords and stopwords),
    )

    top_term = str(filtered_df.iloc[0]["term"]) if not filtered_df.empty else "n/a"
    return DiagnosticResult(
        name="term_frequency",
        title="Token Frequency Distribution",
        chart=chart,
        data=data_df,
        metrics={
            "top_n": top_n,
            "most_frequent_term": top_term,
            "top_term_count": int(filtered_df.iloc[0]["total_count"])
            if not filtered_df.empty
            else 0,
        },
        warnings=[],
        description=(
            "Counts the most common words across all documents, colored by which group they come from. "
            "Comparing raw words against the cleaned list (after removing everyday filler words like "
            "'the' and 'and') makes it easy to spot repeated boilerplate or leftover formatting noise."
        ),
    )


def run_dispersion(
    dataset: ValidatedDataset,
    terms: Sequence[str] | None = None,
    mode: Literal["corpus", "document"] = "corpus",
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
    top_n_auto: int = 8,
    max_points: int = 5000,
) -> DiagnosticResult:
    """Yellowbrick DispersionPlot upgraded for binary classification.

    - ``mode="corpus"``: shows where target terms occur across dataset row order, colored by class.
    - ``mode="document"``: shows where target terms occur within documents (0%=start to 100%=end),
      exposing header/footer boilerplate.
    """
    if mode not in {"corpus", "document"}:
        raise ValueError("mode must be 'corpus' or 'document'.")

    if terms is None or len(terms) == 0:
        div = compute_dividing_terms_table(
            dataset.texts,
            dataset.y,
            dataset.pos_name,
            dataset.neg_name,
            ngram_range=(1, 1),
            metric="log_odds",
            stopwords=stopwords,
            exclude_terms=exclude_terms,
        )
        half = max(1, top_n_auto // 2)
        auto_pos = div[div["score"] > 0].head(half)["term"].tolist()
        auto_neg = div[div["score"] < 0].tail(half)["term"].tolist()
        target_terms = auto_pos + auto_neg
    else:
        target_terms = [str(t).strip().lower() for t in terms if str(t).strip()]

    patterns = {
        term: re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
        for term in target_terms
    }

    rows: list[dict[str, object]] = []
    labels = dataset.index_labels(np.arange(len(dataset.texts)))
    for doc_idx, (text, cls_name) in enumerate(
        zip(dataset.texts, dataset.class_labels, strict=False)
    ):
        text_len = max(len(text), 1)
        for term, pat in patterns.items():
            if mode == "corpus":
                if pat.search(text):
                    rows.append(
                        {
                            "term": term,
                            "position": doc_idx,
                            "class_label": cls_name,
                            "doc_index": labels[doc_idx],
                            "snippet": truncate_snippet(text, 120),
                        }
                    )
            else:
                for m in pat.finditer(text):
                    rel_pos = round(m.start() / text_len * 100.0, 2)
                    rows.append(
                        {
                            "term": term,
                            "position": rel_pos,
                            "class_label": cls_name,
                            "doc_index": labels[doc_idx],
                            "snippet": truncate_snippet(text, 120),
                        }
                    )

    disp_df = pd.DataFrame(
        rows,
        columns=["term", "position", "class_label", "doc_index", "snippet"],
    )

    warnings: list[DiagnosticWarning] = []
    if mode == "document" and not disp_df.empty:
        # Check if any term is heavily concentrated in first 15% (header) or last 15% (footer)
        boundary_terms = []
        for term, grp in disp_df.groupby("term"):
            if len(grp) < 5:
                continue
            head_share = float((grp["position"] <= 15.0).mean())
            tail_share = float((grp["position"] >= 85.0).mean())
            if head_share >= 0.70 or tail_share >= 0.70:
                loc = "header (first 15%)" if head_share >= 0.70 else "footer (last 15%)"
                boundary_terms.append(f"'{term}' ({loc})")
        if boundary_terms:
            warnings.append(
                DiagnosticWarning(
                    severity="warning",
                    category="Positional Boilerplate",
                    message=(
                        "Terms heavily concentrated at document boundaries: "
                        + ", ".join(boundary_terms[:5])
                        + "."
                    ),
                    evidence={"boundary_terms": boundary_terms},
                )
            )

    plot_df = disp_df
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(n=max_points, random_state=42)

    chart = build_dispersion_chart(
        plot_df=plot_df,
        terms=target_terms,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        mode=mode,
        n_docs=len(dataset.texts),
    )

    return DiagnosticResult(
        name="dispersion",
        title=f"Lexical Dispersion Plot ({'Corpus Order' if mode == 'corpus' else 'Within-Document Position'})",
        chart=chart,
        data=disp_df,
        metrics={
            "mode": mode,
            "n_terms": len(target_terms),
            "n_occurrences": len(disp_df),
        },
        warnings=warnings,
        description=(
            "Shows which rows of your dataset contain each word, from the first row to the last. "
            "If tick marks clump in one slice of the chart, that word only showed up in a certain batch or time window."
            if mode == "corpus"
            else "Maps where each word appears inside a document, from the very beginning (0%) to the "
            "very end (100%). If marks pile up near 0% or 100%, that word is likely part of a copy-pasted "
            "header, greeting, or footer rather than the main message."
        ),
    )


def run_word_correlation(
    dataset: ValidatedDataset,
    terms: Sequence[str] | None = None,
    top_n: int = 16,
    mode: Literal["all", "diff"] = "all",
    stopwords: frozenset[str] = frozenset(),
    exclude_terms: Iterable[str] | None = None,
) -> DiagnosticResult:
    """Yellowbrick WordCorrelationPlot: term co-occurrence correlation matrix (all or class-diff)."""
    if mode not in {"all", "diff"}:
        raise ValueError("mode must be 'all' or 'diff'.")

    cleaned = mask_terms_series(dataset.texts, exclude_terms)
    if terms is None or len(terms) == 0:
        div = compute_dividing_terms_table(
            dataset.texts,
            dataset.y,
            dataset.pos_name,
            dataset.neg_name,
            ngram_range=(1, 1),
            metric="log_odds",
            stopwords=stopwords,
            exclude_terms=exclude_terms,
        )
        half = max(2, top_n // 2)
        pos_terms = div[div["score"] > 0].head(half)["term"].tolist()
        neg_terms = div[div["score"] < 0].tail(half)["term"].tolist()
        target_terms = list(dict.fromkeys(pos_terms + neg_terms))
    else:
        target_terms = list(dict.fromkeys(str(t).strip().lower() for t in terms if str(t).strip()))

    if len(target_terms) < 2:
        empty_df = pd.DataFrame(columns=["term_a", "term_b", "correlation"])
        return DiagnosticResult(
            name="word_correlation",
            title="Word Co-Occurrence Correlation",
            chart=None,
            data=empty_df,
            metrics={"n_terms": len(target_terms)},
            warnings=[
                DiagnosticWarning(
                    severity="info",
                    category="Insufficient Terms",
                    message="Need at least 2 terms to compute a word correlation matrix.",
                )
            ],
        )

    cv = CountVectorizer(
        vocabulary=target_terms,
        binary=True,
        token_pattern=VECTORIZER_TOKEN_PATTERN,
    )
    X_bin = cv.fit_transform(cleaned).toarray().astype(float)

    def _safe_corr(mat: np.ndarray) -> np.ndarray:
        if mat.shape[0] < 2:
            return np.zeros((mat.shape[1], mat.shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.corrcoef(mat, rowvar=False)
        c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
        return c

    if mode == "all":
        corr_mat = _safe_corr(X_bin)
        subtitle = "How often two words appear together in the same document"
        plain_desc = (
            "A grid showing which words tend to travel together in the same documents. Darker blue "
            "squares mean two words almost always show up as a pair—great for spotting linked template "
            "words (like a month name paired with a year and ticket number). Hover any square for the exact score."
        )
    else:
        pos_corr = _safe_corr(X_bin[dataset.y == 1])
        neg_corr = _safe_corr(X_bin[dataset.y == 0])
        corr_mat = pos_corr - neg_corr
        subtitle = f"Pairs that travel together more in '{dataset.pos_name}' (blue) vs '{dataset.neg_name}' (orange)"
        plain_desc = (
            f"Shows word pairs that appear together much more often in '{dataset.pos_name}' (blue) "
            f"than in '{dataset.neg_name}' (orange). Strong colored squares point to group-specific phrases or templates."
        )

    records = []
    strong_pairs = []
    for i, t_a in enumerate(target_terms):
        for j, t_b in enumerate(target_terms):
            val = float(corr_mat[i, j])
            records.append({"term_a": t_a, "term_b": t_b, "correlation": round(val, 4)})
            if i < j and abs(val) >= 0.45:
                strong_pairs.append((t_a, t_b, round(val, 3)))

    corr_df = pd.DataFrame(records)
    strong_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    warnings: list[DiagnosticWarning] = []
    if strong_pairs:
        pair_txt = ", ".join(f"({a}, {b}: {v:+.2f})" for a, b, v in strong_pairs[:4])
        warnings.append(
            DiagnosticWarning(
                severity="info",
                category="Correlated Term Clusters",
                message=f"Strongly co-occurring term pairs detected: {pair_txt}.",
                evidence={"top_pairs": strong_pairs[:10]},
            )
        )

    chart = build_word_correlation_chart(
        corr_df=corr_df,
        terms=target_terms,
        subtitle=subtitle,
        annotate=len(target_terms) <= 16,
    )

    return DiagnosticResult(
        name="word_correlation",
        title=f"Word Co-Occurrence Correlation ({'Class Difference' if mode == 'diff' else 'Overall'})",
        chart=chart,
        data=corr_df,
        metrics={
            "mode": mode,
            "n_terms": len(target_terms),
            "strong_pairs_count": len(strong_pairs),
        },
        warnings=warnings,
        description=plain_desc,
    )


def run_context(
    dataset: ValidatedDataset,
    term: str,
    n: int = 10,
    window: int = 70,
) -> DiagnosticResult:
    """Key-Word-In-Context (KWIC) concordance table balanced across Positive and Negative classes.

    Returns ``n`` rows (fewer only if fewer documents match), each a different document:
    half from each class, the odd row going to the positive class, and any shortfall in one
    class filled from the other.
    """
    cleaned_term = str(term).strip()
    if not cleaned_term:
        raise ValueError("term must be a non-empty string.")
    if n < 1:
        raise ValueError("n must be at least 1.")

    pat = re.compile(r"(?<!\w)(" + re.escape(cleaned_term) + r")(?!\w)", re.IGNORECASE)
    pos_matches: list[dict[str, object]] = []
    neg_matches: list[dict[str, object]] = []

    for doc_idx, (text, label_bin, cls_name) in enumerate(
        zip(dataset.texts, dataset.y, dataset.class_labels, strict=False)
    ):
        m = pat.search(text)
        if not m:
            continue
        start = max(0, m.start() - window)
        end = min(len(text), m.end() + window)
        left = " ".join(text[start : m.start()].split())
        match_txt = m.group(1)
        right = " ".join(text[m.end() : end].split())
        if start > 0:
            left = "…" + left
        if end < len(text):
            right = right + "…"
        row = {
            "doc_index": doc_idx,  # position; mapped to the caller's index label below
            "class_label": cls_name,
            "left_context": left,
            "match": match_txt,
            "right_context": right,
        }
        if label_bin == 1:
            pos_matches.append(row)
        else:
            neg_matches.append(row)

    total_pos = len(pos_matches)
    total_neg = len(neg_matches)
    n_pos_docs = max(int((dataset.y == 1).sum()), 1)
    n_neg_docs = max(int((dataset.y == 0).sum()), 1)

    # Balanced split; whichever class runs short hands its share to the other.
    n_pos_take = min(total_pos, (n + 1) // 2)
    n_neg_take = min(total_neg, n - n_pos_take)
    n_pos_take = min(total_pos, n - n_neg_take)
    selected = pos_matches[:n_pos_take] + neg_matches[:n_neg_take]
    for row in selected:
        row["doc_index"] = dataset.index_labels([row["doc_index"]])[0]

    df_ctx = pd.DataFrame(
        selected,
        columns=["doc_index", "class_label", "left_context", "match", "right_context"],
    )

    return DiagnosticResult(
        name="context",
        title=f"Key-Word-In-Context (KWIC): {cleaned_term!r}",
        chart=None,
        data=df_ctx,
        metrics={
            "term": cleaned_term,
            f"{dataset.pos_name}_matches": total_pos,
            f"{dataset.neg_name}_matches": total_neg,
            f"{dataset.pos_name}_doc_pct": round(total_pos / n_pos_docs * 100, 2),
            f"{dataset.neg_name}_doc_pct": round(total_neg / n_neg_docs * 100, 2),
        },
        warnings=[],
        description=(
            f"Showing {len(df_ctx)} sample occurrences of '{cleaned_term}' "
            f"({total_pos} in {dataset.pos_name}, {total_neg} in {dataset.neg_name})."
        ),
    )
