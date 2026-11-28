"""Tokenization, stopword resolution, term masking, and compiled artifact patterns."""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9'_]{1,}\b")
TOKEN_RE = re.compile(r"\b\w+\b")

# Token pattern shared by every CountVectorizer / TfidfVectorizer in textray.
VECTORIZER_TOKEN_PATTERN = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9'_]+\b"

_MONTH_ANY = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)

# Compiled regex artifact patterns for leakage / spurious signal scanning
ARTIFACT_PATTERNS: dict[str, re.Pattern[str]] = {
    # Month names. "may" and "march" are ordinary English words, and short forms such as
    # "mar"/"dec"/"jan" are ambiguous, so those only count when next to a day number or a year.
    "months": re.compile(
        r"\b(?:january|february|april|june|july|august|september|october|november|december)\b"
        r"|\b" + _MONTH_ANY + r"\.?\s+(?:\d{1,2}(?:st|nd|rd|th)?|(?:19|20)\d{2})\b"
        r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH_ANY + r"\b",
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


# ~40 high-frequency function words: removes grammatical glue but keeps negations, pronouns,
# modals and quantifiers, which often carry class signal (e.g. "not", "never", "you").
SHORT_STOP_WORDS: frozenset[str] = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "were",
        "which",
        "with",
    ]
)

# scikit-learn's 318-word English list plus contractions and chatty filler common in
# emails, tickets and transcripts.
LONG_STOP_WORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS) | frozenset(
    [
        "i'm",
        "i've",
        "i'd",
        "i'll",
        "you're",
        "you've",
        "you'd",
        "you'll",
        "he's",
        "she's",
        "it's",
        "we're",
        "we've",
        "we'd",
        "we'll",
        "they're",
        "they've",
        "they'd",
        "they'll",
        "that's",
        "there's",
        "here's",
        "what's",
        "who's",
        "let's",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "hasn't",
        "haven't",
        "hadn't",
        "doesn't",
        "don't",
        "didn't",
        "won't",
        "wouldn't",
        "shan't",
        "shouldn't",
        "can't",
        "cannot",
        "couldn't",
        "mustn't",
        "im",
        "ive",
        "id",
        "youre",
        "theyre",
        "thats",
        "theres",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "cant",
        "couldnt",
        "wouldnt",
        "shouldnt",
        "wont",
        "also",
        "just",
        "like",
        "really",
        "get",
        "got",
        "gets",
        "getting",
        "go",
        "going",
        "goes",
        "went",
        "gone",
        "make",
        "made",
        "makes",
        "say",
        "said",
        "says",
        "use",
        "used",
        "using",
        "one",
        "two",
        "us",
        "may",
        "might",
        "shall",
        "would",
        "could",
        "ok",
        "okay",
        "yes",
        "yeah",
        "hi",
        "hello",
        "thanks",
        "thank",
        "please",
        "regards",
        "dear",
    ]
)

STOPWORD_PRESETS: dict[str, frozenset[str]] = {
    "short": SHORT_STOP_WORDS,
    "english": frozenset(ENGLISH_STOP_WORDS),
    "long": LONG_STOP_WORDS,
}


# Everything the "no dates" ablation removes: month mentions, numeric dates, years and times.
DATE_PATTERNS: tuple[str, ...] = ("months", "numeric_dates", "years", "times")


def strip_dates(texts: pd.Series) -> pd.Series:
    """Replace month mentions, numeric dates, years and clock times with a space."""
    out = texts
    for name in DATE_PATTERNS:
        out = out.str.replace(ARTIFACT_PATTERNS[name], " ", regex=True)
    return out


def resolve_stopwords(stopwords: str | Iterable[str] | None) -> frozenset[str]:
    """Normalize a stopword specification into a lowercase frozenset.

    Presets: ``"short"`` (~40 function words), ``"english"`` (scikit-learn's 318 words, the
    default) and ``"long"`` (``"english"`` plus contractions and conversational filler).
    ``None`` disables stopword removal; any iterable is used as a custom list.
    """
    if stopwords is None:
        return frozenset()
    if isinstance(stopwords, str):
        preset = STOPWORD_PRESETS.get(stopwords.strip().lower())
        if preset is not None:
            return preset
        raise ValueError(
            f"Unsupported stopwords preset '{stopwords}'. Use one of "
            f"{sorted(STOPWORD_PRESETS)}, None, or an iterable of words."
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
