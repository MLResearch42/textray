"""Tokenization, stopword resolution, term masking, and compiled artifact patterns."""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9'_]{1,}\b")
TOKEN_RE = re.compile(r"\b\w+\b")

# Compiled regex artifact patterns for leakage / spurious signal scanning
ARTIFACT_PATTERNS: dict[str, re.Pattern[str]] = {
    "months": re.compile(
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
        re.IGNORECASE,
    ),
    "numeric_dates": re.compile(
        r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
    ),
    "years": re.compile(r"\b(?:19|20)\d{2}\b"),
    "times": re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|utc|est|pst)?\b", re.IGNORECASE),
    "page_numbers": re.compile(
        r"\b(?:page|pg\.?|p\.)\s*\d+(?:\s*(?:of|/)\s*\d+)?\b", re.IGNORECASE
    ),
    "currency": re.compile(
        r"(?:[$€£¥]\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:usd|eur|gbp|dollars?)\b)",
        re.IGNORECASE,
    ),
    "urls": re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE),
    "emails": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "ids_or_codes": re.compile(r"\b[A-Z]{2,5}[-_#]\d{2,}\b"),
    "all_caps_words": re.compile(r"\b[A-Z]{3,}\b"),
    "bracketed_tags": re.compile(r"\[[^\]]{2,40}\]"),
}


def resolve_stopwords(stopwords: str | Iterable[str] | None) -> frozenset[str]:
    """Normalize stopword specification into a lowercase frozenset."""
    if stopwords is None:
        return frozenset()
    if isinstance(stopwords, str):
        if stopwords.lower() == "english":
            return frozenset(ENGLISH_STOP_WORDS)
        raise ValueError(
            f"Unsupported stopwords preset '{stopwords}'. Use 'english', None, or an iterable."
        )
    return frozenset(str(w).strip().lower() for w in stopwords if str(w).strip())


def merge_exclude_terms(
    base_terms: Iterable[str] | None,
    extra_terms: Iterable[str] | None,
) -> tuple[str, ...]:
    """Combine and deduplicate excluded terms into a deterministic sorted tuple."""
    merged: set[str] = set()
    for src in (base_terms, extra_terms):
        if src is None:
            continue
        for term in src:
            cleaned = str(term).strip().lower()
            if cleaned:
                merged.add(cleaned)
    return tuple(sorted(merged))


def mask_terms_series(texts: pd.Series, exclude_terms: Iterable[str] | None) -> pd.Series:
    """Mask excluded unigrams or multi-word phrases from a text Series (case-insensitive)."""
    terms = merge_exclude_terms(exclude_terms, None)
    if not terms:
        return texts
    # Match longer phrases before shorter substrings
    ordered = sorted(terms, key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(t) for t in ordered) + r")(?!\w)",
        re.IGNORECASE,
    )
    return texts.str.replace(pattern, " ", regex=True)


def tokenize_words(
    text: str,
    stopwords: frozenset[str] = frozenset(),
    lowercase: bool = True,
) -> list[str]:
    """Extract alphabetic/alphanumeric word tokens from a string."""
    tokens = WORD_RE.findall(text)
    if lowercase:
        tokens = [t.lower() for t in tokens]
    if stopwords:
        tokens = [t for t in tokens if t.lower() not in stopwords]
    return tokens


def truncate_snippet(text: str, max_chars: int = 180) -> str:
    """Compact whitespace and truncate a document for readable tooltips and tables."""
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"
