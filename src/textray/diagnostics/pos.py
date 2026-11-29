"""Yellowbrick PosTagVisualizer equivalent: Part-of-Speech distribution by class."""

from __future__ import annotations

import re
from collections import Counter
from typing import Literal

import numpy as np
import pandas as pd

from textray.core.result import DiagnosticResult, DiagnosticWarning
from textray.core.validation import ValidatedDataset
from textray.visuals.lexical_charts import build_pos_chart

PosBackend = Literal["auto", "spacy", "nltk"]

_UNIVERSAL_TAGS = [
    "NOUN",
    "VERB",
    "ADJ",
    "ADV",
    "PROPN",
    "NUM",
    "PRON",
    "ADP",
    "DET",
    "CONJ",
    "PUNCT",
    "OTHER",
]

# Map NLTK Penn Treebank tags to Universal POS tags without requiring universal_tagset corpus
_PTB_TO_UPOS: dict[str, str] = {
    "NN": "NOUN",
    "NNS": "NOUN",
    "NNP": "PROPN",
    "NNPS": "PROPN",
    "VB": "VERB",
    "VBD": "VERB",
    "VBG": "VERB",
    "VBN": "VERB",
    "VBP": "VERB",
    "VBZ": "VERB",
    "MD": "VERB",
    "JJ": "ADJ",
    "JJR": "ADJ",
    "JJS": "ADJ",
    "RB": "ADV",
    "RBR": "ADV",
    "RBS": "ADV",
    "WRB": "ADV",
    "CD": "NUM",
    "PRP": "PRON",
    "PRP$": "PRON",
    "WP": "PRON",
    "WP$": "PRON",
    "IN": "ADP",
    "TO": "ADP",
    "DT": "DET",
    "PDT": "DET",
    "WDT": "DET",
    "CC": "CONJ",
    ".": "PUNCT",
    ",": "PUNCT",
    ":": "PUNCT",
    "``": "PUNCT",
    "''": "PUNCT",
    "-LRB-": "PUNCT",
    "-RRB-": "PUNCT",
}

_SPACY_TO_UPOS: dict[str, str] = {
    "NOUN": "NOUN",
    "PROPN": "PROPN",
    "VERB": "VERB",
    "AUX": "VERB",
    "ADJ": "ADJ",
    "ADV": "ADV",
    "NUM": "NUM",
    "PRON": "PRON",
    "ADP": "ADP",
    "DET": "DET",
    "CCONJ": "CONJ",
    "SCONJ": "CONJ",
    "PUNCT": "PUNCT",
}

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9']+|[.,!?;:()\[\]]")
_NUM_RE = re.compile(r"^\d+(?:[.,:/-]\d+)*$")
_PUNCT_RE = re.compile(r"^[.,!?;:()\[\]]+$")
_DETS = {"the", "a", "an", "this", "that", "these", "those", "some", "any", "each", "every"}
_ADPS = {
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "from",
    "to",
    "of",
    "about",
    "into",
    "over",
    "after",
    "under",
}
_CONJS = {"and", "or", "but", "nor", "yet", "so", "because", "although", "while", "if", "when"}
_PRONS = {
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "my",
    "your",
    "our",
    "their",
}


_POS_INSTALL_HINT = "Install the optional POS backends with `pip install textray[pos]`."


def _tag_with_spacy(texts: list[str], spacy_model: str = "en_core_web_sm") -> list[list[str]]:
    try:
        import spacy
    except ImportError as exc:
        raise ImportError(f"backend='spacy' needs spaCy. {_POS_INSTALL_HINT}") from exc

    try:
        nlp = spacy.load(spacy_model, disable=["ner", "parser", "lemmatizer"])
    except OSError as exc:
        raise OSError(
            f"spaCy model '{spacy_model}' is not installed. It is not on PyPI: run "
            f"`python -m spacy download {spacy_model}`, or install its wheel file offline."
        ) from exc
    result: list[list[str]] = []
    for doc in nlp.pipe(texts, batch_size=64):
        result.append([_SPACY_TO_UPOS.get(tok.pos_, "OTHER") for tok in doc if not tok.is_space])
    return result


def _tag_with_nltk(texts: list[str], auto_download: bool = True) -> list[list[str]]:
    try:
        import nltk
    except ImportError as exc:
        raise ImportError(f"backend='nltk' needs NLTK. {_POS_INSTALL_HINT}") from exc

    tagger_resources = [
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    found = False
    for path, _ in tagger_resources:
        try:
            nltk.data.find(path)
            found = True
            break
        except LookupError:
            continue

    if not found and auto_download:
        try:
            # nltk.download returns False (rather than raising) when the download fails.
            found = bool(nltk.download("averaged_perceptron_tagger_eng", quiet=True))
        except Exception:
            found = False

    if not found:
        raise LookupError("NLTK POS tagger resource is not available.")

    tagged_docs: list[list[str]] = []
    for text in texts:
        tokens = _TOKEN_SPLIT_RE.findall(text)
        if not tokens:
            tagged_docs.append([])
            continue
        pairs = nltk.pos_tag(tokens)
        tagged_docs.append([_PTB_TO_UPOS.get(tag, "OTHER") for _, tag in pairs])
    return tagged_docs


def _tag_heuristic_fallback(texts: list[str]) -> list[list[str]]:
    """Lightweight offline lexical/morphological POS fallback when model files are unavailable."""
    tagged_docs: list[list[str]] = []
    for text in texts:
        tokens = _TOKEN_SPLIT_RE.findall(text)
        tags: list[str] = []
        for idx, tok in enumerate(tokens):
            low = tok.lower()
            if _PUNCT_RE.match(tok):
                tags.append("PUNCT")
            elif _NUM_RE.match(tok):
                tags.append("NUM")
            elif low in _DETS:
                tags.append("DET")
            elif low in _ADPS:
                tags.append("ADP")
            elif low in _CONJS:
                tags.append("CONJ")
            elif low in _PRONS:
                tags.append("PRON")
            elif idx > 0 and tok[0].isupper() and any(c.islower() for c in tok):
                tags.append("PROPN")
            elif low.endswith(("ly",)):
                tags.append("ADV")
            elif low.endswith(("ing", "ed", "ize", "ise", "ate")):
                tags.append("VERB")
            elif low.endswith(("ous", "ful", "able", "ible", "al", "ic", "ive", "less")):
                tags.append("ADJ")
            else:
                tags.append("NOUN")
        tagged_docs.append(tags)
    return tagged_docs


def run_pos_distribution(
    dataset: ValidatedDataset,
    backend: PosBackend = "auto",
    spacy_model: str = "en_core_web_sm",
    normalize: bool = True,
    sample_n: int = 2000,
    auto_download: bool = True,
    random_state: int = 42,
) -> DiagnosticResult:
    """Compare Part-of-Speech tag distributions between Positive and Negative classes."""
    n_total = len(dataset.texts)
    if n_total > sample_n:
        rng = np.random.default_rng(random_state)
        pos_idx = np.where(dataset.y == 1)[0]
        neg_idx = np.where(dataset.y == 0)[0]
        half = sample_n // 2
        sel_pos = rng.choice(pos_idx, size=min(len(pos_idx), half), replace=False)
        sel_neg = rng.choice(
            neg_idx, size=min(len(neg_idx), sample_n - len(sel_pos)), replace=False
        )
        sel = np.concatenate([sel_pos, sel_neg])
        texts_list = dataset.texts.iloc[sel].tolist()
        y_sub = dataset.y[sel]
    else:
        texts_list = dataset.texts.tolist()
        y_sub = dataset.y

    used_backend = ""
    warnings: list[DiagnosticWarning] = []

    if backend == "spacy":
        tagged = _tag_with_spacy(texts_list, spacy_model=spacy_model)
        used_backend = f"spacy ({spacy_model})"
    elif backend == "nltk":
        tagged = _tag_with_nltk(texts_list, auto_download=auto_download)
        used_backend = "nltk"
    elif backend == "auto":
        try:
            tagged = _tag_with_spacy(texts_list, spacy_model=spacy_model)
            used_backend = f"spacy ({spacy_model})"
        except Exception:
            try:
                tagged = _tag_with_nltk(texts_list, auto_download=auto_download)
                used_backend = "nltk"
            except Exception:
                tagged = _tag_heuristic_fallback(texts_list)
                used_backend = "heuristic-fallback"
                warnings.append(
                    DiagnosticWarning(
                        severity="info",
                        category="POS Fallback Active",
                        message=(
                            f"Neither spaCy model '{spacy_model}' nor the NLTK perceptron tagger "
                            "was available, so a lightweight built-in tagger was used. For full "
                            "accuracy, `pip install textray[pos]` and then run "
                            f"`python -m spacy download {spacy_model}`."
                        ),
                    )
                )
    else:
        raise ValueError(f"Unsupported backend '{backend}'. Use 'auto', 'spacy', or 'nltk'.")

    pos_counter: Counter[str] = Counter()
    neg_counter: Counter[str] = Counter()
    for tags, lbl in zip(tagged, y_sub, strict=False):
        if lbl == 1:
            pos_counter.update(tags)
        else:
            neg_counter.update(tags)

    pos_total = max(sum(pos_counter.values()), 1)
    neg_total = max(sum(neg_counter.values()), 1)

    rows = []
    for tag in _UNIVERSAL_TAGS:
        pc = pos_counter.get(tag, 0)
        nc = neg_counter.get(tag, 0)
        p_pct = pc / pos_total * 100.0
        n_pct = nc / neg_total * 100.0
        rows.append(
            {
                "pos_tag": tag,
                "pos_count": pc,
                "neg_count": nc,
                "pos_pct": round(p_pct, 2),
                "neg_pct": round(n_pct, 2),
                "pct_diff": round(p_pct - n_pct, 2),
            }
        )

    pos_df = (
        pd.DataFrame(rows)
        .sort_values("pct_diff", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )

    # Alert on large structural POS divergence (e.g. > 5pp gap in PROPN or NUM)
    big_shifts = pos_df[pos_df["pct_diff"].abs() >= 5.0]
    if not big_shifts.empty:
        top_shift = big_shifts.iloc[0]
        warnings.append(
            DiagnosticWarning(
                severity="warning",
                category="Stylometric / POS Shift",
                message=(
                    f"Tag '{top_shift['pos_tag']}' differs by {top_shift['pct_diff']:+.1f}pp "
                    f"({top_shift['pos_pct']:.1f}% in {dataset.pos_name} vs {top_shift['neg_pct']:.1f}% in {dataset.neg_name})."
                ),
                evidence={
                    "tag": str(top_shift["pos_tag"]),
                    "pct_diff": float(top_shift["pct_diff"]),
                },
            )
        )

    chart = build_pos_chart(
        pos_df=pos_df,
        pos_name=dataset.pos_name,
        neg_name=dataset.neg_name,
        normalize=normalize,
        backend_label=used_backend,
    )

    return DiagnosticResult(
        name="pos_distribution",
        title="Part-of-Speech (POS) Tag Distribution",
        chart=chart,
        data=pos_df,
        metrics={
            "backend": used_backend,
            "docs_tagged": len(texts_list),
            "largest_pos_shift_tag": str(pos_df.iloc[0]["pos_tag"]) if not pos_df.empty else "n/a",
            "largest_pos_shift_pp": float(pos_df.iloc[0]["pct_diff"]) if not pos_df.empty else 0.0,
        },
        warnings=warnings,
        description=(
            f"Compares the mix of grammar types—like nouns, verbs, adjectives, names, and numbers—"
            f"between '{dataset.pos_name}' and '{dataset.neg_name}' (tagged using {used_backend}). "
            "Big gaps on the right-hand difference chart (for example, way more numbers or proper names "
            "in one group) often mean the two groups have different document formats or writing styles."
        ),
    )
