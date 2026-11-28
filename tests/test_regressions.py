"""Regression tests for bugs found in the 0.1.0 review."""

from __future__ import annotations

import json
import math
import sys
import types
import warnings

import altair as alt
import numpy as np
import pandas as pd
import pytest

import textray as tr
from textray.core.html_assets import inline_vega_bundle, script_safe_json
from textray.core.text_utils import ARTIFACT_PATTERNS, resolve_stopwords, strip_dates
from textray.diagnostics import surrogates
from textray.diagnostics.artifacts import extract_surface_features
from textray.visuals.theme import apply_theme

# ---------------------------------------------------------------------------
# duplicates(): the max_pairs cap must not hide conflicts or shrink counts
# ---------------------------------------------------------------------------


def _dup_frame() -> pd.DataFrame:
    texts, labels = [], []
    # 30 identical "normal" docs = 435 exact, non-conflicting pairs found first
    for _ in range(30):
        texts.append("weekly newsletter with the usual updates")
        labels.append("normal")
    # One contradictory pair, discovered last
    texts += ["server room flooded call facilities", "server room flooded call facilities"]
    labels += ["urgent", "normal"]
    for i in range(40):
        texts.append(f"distinct filler document {i} about subject {i * 13}")
        labels.append("urgent" if i % 2 else "normal")
    return pd.DataFrame({"text": texts, "label": labels})


def test_duplicate_conflicts_survive_small_max_pairs() -> None:
    ray = tr.analyze(_dup_frame(), "text", "label", positive_label="urgent")
    res = ray.duplicates(max_pairs=5)
    assert res.metrics["exact_pairs"] == 30 * 29 // 2 + 1
    assert res.metrics["label_conflicts"] == 1
    assert len(res.data) == 5
    assert bool(res.data.iloc[0]["label_conflict"])  # conflicts are listed first
    assert any(w.category == "Contradictory Duplicate Labels" for w in res.warnings)
    conflict_docs = res.extras["conflicting_docs"]
    assert sorted(conflict_docs["doc_index"]) == [30, 31]


def test_duplicate_conflict_flag_can_be_turned_off() -> None:
    ray = tr.analyze(_dup_frame(), "text", "label", positive_label="urgent")
    res = ray.duplicates(flag_conflicts=False)
    assert res.metrics["label_conflicts"] == 1  # still counted
    assert not any(w.category == "Contradictory Duplicate Labels" for w in res.warnings)
    assert "conflicting_docs" not in res.extras


# ---------------------------------------------------------------------------
# HTML: document text must not be able to break out of <script>
# ---------------------------------------------------------------------------

PAYLOAD = "</script><script>window.PWNED=1</script>"


def test_report_escapes_script_in_document_text() -> None:
    df = tr.make_leaky_dataset(n_samples=120, random_state=1)
    df.loc[0, "text"] = df.loc[0, "text"] + " " + PAYLOAD
    df.loc[1, "text"] = df.loc[0, "text"]  # duplicate pair -> snippet in a chart/table
    ray = tr.analyze(df[["text", "label"]], "text", "label", positive_label="urgent")
    html_out = ray.report(include_embeddings=False, include_pos=False, progress=False)
    assert "<script>window.PWNED" not in html_out
    res = ray.duplicates()
    assert "<script>window.PWNED" not in res._to_standalone_html()
    assert "<script>window.PWNED" not in res._repr_html_()


def test_script_safe_json_round_trips() -> None:
    import json

    original = {"snippet": "a </script> & <b>   end"}
    escaped = script_safe_json(json.dumps(original))
    assert "<" not in escaped and ">" not in escaped
    assert json.loads(escaped) == original


# ---------------------------------------------------------------------------
# dividing_terms(metric="tfidf") for n-grams spanning a removed stopword
# ---------------------------------------------------------------------------


def test_tfidf_scores_bigrams_that_span_stopwords() -> None:
    texts = ["urgent the outage now"] * 20 + ["calm weekly digest"] * 20
    labels = ["urgent"] * 20 + ["normal"] * 20
    ray = tr.analyze(
        pd.DataFrame({"text": texts, "label": labels}), "text", "label", positive_label="urgent"
    )
    res = ray.dividing_terms(ngrams=(2,), metric="tfidf")
    row = res.data.set_index("term").loc["urgent outage"]
    assert row["tfidf_diff"] > 0


def test_stopword_presets_and_per_call_override() -> None:
    short, english, long_ = (resolve_stopwords(k) for k in ("short", "english", "long"))
    assert short < english < long_
    assert "not" not in short and "not" in english
    with pytest.raises(ValueError):
        resolve_stopwords("medium")
    texts = ["this is not the urgent outage"] * 15 + ["the weekly digest is here"] * 15
    labels = ["urgent"] * 15 + ["normal"] * 15
    ray = tr.analyze(
        pd.DataFrame({"text": texts, "label": labels}), "text", "label", positive_label="urgent"
    )
    default_terms = set(ray.dividing_terms(ngrams=(1,)).data["term"])
    short_terms = set(ray.dividing_terms(ngrams=(1,), stopwords="short").data["term"])
    assert "not" not in default_terms and "not" in short_terms


# ---------------------------------------------------------------------------
# linear_drivers(penalty="l1") must be L1 on every scikit-learn version
# ---------------------------------------------------------------------------


def test_l1_penalty_is_sparse(ray: tr.TextRay) -> None:
    l1 = ray.linear_drivers(penalty="l1").metrics["nonzero_features"]
    l2 = ray.linear_drivers(penalty="l2").metrics["nonzero_features"]
    assert l1 < l2 / 5


def test_l1_penalty_on_pre_18_sklearn_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(surrogates, "_SKLEARN_HAS_L1_RATIO_API", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surrogates._make_logreg("l1", C=1.0, random_state=0)
    assert model.get_params()["penalty"] == "l1"


# ---------------------------------------------------------------------------
# Month pattern: "may" as a verb is not a date
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "is_month"),
    [
        ("you may proceed", False),
        ("a protest march downtown", False),
        ("mar the finish", False),
        ("Filed on May 5", True),
        ("the 3rd of March", True),
        ("due Dec. 2024", True),
        ("August", True),
    ],
)
def test_months_pattern(text: str, is_month: bool) -> None:
    assert bool(ARTIFACT_PATTERNS["months"].search(text)) is is_month


def test_may_as_verb_is_not_date_leakage() -> None:
    texts = ["you may proceed with the request"] * 20 + ["request received, thanks"] * 20
    labels = ["urgent"] * 20 + ["normal"] * 20
    ray = tr.analyze(
        pd.DataFrame({"text": texts, "label": labels}), "text", "label", positive_label="urgent"
    )
    pattern_df = ray.pattern_audit().data.set_index("pattern")
    assert pattern_df.loc["months", "pos_pct"] == 0
    assert strip_dates(pd.Series(["you may proceed"])).iloc[0] == "you may proceed"


# ---------------------------------------------------------------------------
# Performance-motivated changes keep their output
# ---------------------------------------------------------------------------


def _surface_reference(text: str) -> dict[str, float]:
    import re

    words = text.split()
    n_chars = len(text)
    return {
        "char_count": n_chars,
        "word_count": len(words),
        "sentence_count": (
            max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()])) if n_chars else 0
        ),
        "avg_word_len": sum(len(w) for w in words) / len(words) if words else 0.0,
        "digit_ratio": len(re.findall(r"\d", text)) / max(n_chars, 1),
        "uppercase_ratio": sum(c.isupper() for c in text) / max(sum(c.isalpha() for c in text), 1),
        "punctuation_ratio": len(re.findall(r"[^\w\s]", text)) / max(n_chars, 1),
        "newline_count": text.count("\n"),
        "non_ascii_ratio": sum(ord(c) > 127 for c in text) / max(n_chars, 1),
        "url_email_count": len(ARTIFACT_PATTERNS["urls"].findall(text))
        + len(ARTIFACT_PATTERNS["emails"].findall(text)),
    }


def test_surface_features_match_reference() -> None:
    texts = pd.Series(
        [
            "",
            "   ",
            "Hello World!!! See https://x.com or a@b.co.\nNext line 42",
            "ÉCOLE Ünïcode ΑΒΓ straße… done? ٣ digits",
            "...",
            "A. B. C.",
            "no punctuation",
        ]
    )
    got = extract_surface_features(texts)
    want = pd.DataFrame([_surface_reference(t) for t in texts]).astype(float)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False)


def test_label_issue_histogram_is_pre_binned(ray_no_preds: tr.TextRay) -> None:
    spec = ray_no_preds.label_issues().chart_spec()
    assert spec is not None
    n_docs = len(ray_no_preds.dataset.texts)
    assert all(len(rows) < n_docs for rows in spec.get("datasets", {}).values())

    # Every bar must keep its horizontal position once compiled (a cornerRadius on
    # pre-binned bars made Vega-Lite drop it, leaving an empty histogram).
    vl_convert = pytest.importorskip("vl_convert")
    bars: list[dict[str, object]] = []

    def _collect(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "rect" and "encode" in node:
                bars.append(node["encode"]["update"])
            for value in node.values():
                _collect(value)
        elif isinstance(node, list):
            for value in node:
                _collect(value)

    _collect(vl_convert.vegalite_to_vega(spec))
    assert bars and all("x" in b or "x2" in b for b in bars)


def test_embedding_samples_before_encoding(ray: tr.TextRay) -> None:
    seen: list[int] = []

    class CountingEncoder:
        def encode(self, texts: list[str], show_progress_bar: bool = False) -> np.ndarray:
            seen.append(len(texts))
            return np.random.default_rng(0).normal(size=(len(texts), 8))

    n = len(ray.dataset.texts)
    res = ray.embedding_map(method="pca", model=CountingEncoder(), percent_rows_embed=25)
    expected = math.ceil(n * 0.25)
    assert seen == [expected]
    assert res.metrics["docs_embedded"] == expected
    assert res.metrics["outliers_trimmed"] == 0  # trimming is off by default
    with pytest.raises(ValueError):
        ray.embedding_map(method="pca", percent_rows_embed=0)


def test_default_embedding_model_needs_no_download(ray: tr.TextRay) -> None:
    assert ray.embedding_map(method="pca").metrics["embedding_backend"] == "tfidf-svd"


def test_baselines_are_computed_once_and_shared(leaky_df: pd.DataFrame) -> None:
    ray = tr.analyze(leaky_df[["text", "label"]], "text", "label", positive_label="urgent")
    surface = ray.surface_audit()
    ablation = ray.shortcut_ablation()
    ray.label_issues()
    assert len(ray._baselines) == 2  # one TF-IDF baseline + one metadata canary
    assert surface.metrics["metadata_canary_auc"] == ablation.metrics["metadata_canary_auc"]


# ---------------------------------------------------------------------------
# Model metrics respect split_col
# ---------------------------------------------------------------------------


def test_model_metrics_use_non_training_rows(ray: tr.TextRay, leaky_df: pd.DataFrame) -> None:
    n_test = int((leaky_df["split"] == "test").sum())
    res = ray.model_vs_baseline()
    assert res.metrics["eval_rows"] == n_test
    assert res.metrics["eval_splits"] == "test"
    assert ray.error_analysis().metrics["eval_rows"] == n_test
    train = ray.model_vs_baseline(eval_splits=["train"])
    assert train.metrics["eval_rows"] == len(leaky_df) - n_test
    with pytest.raises(ValueError):
        ray.model_vs_baseline(eval_splits=["holdout"])


# ---------------------------------------------------------------------------
# Report: offline JS, error isolation, progress, no global Altair changes
# ---------------------------------------------------------------------------


def test_report_is_offline_and_survives_a_failing_section(
    leaky_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    theme_before = alt.theme.active
    transformer_options_before = dict(alt.data_transformers.options)

    ray = tr.analyze(
        leaky_df,
        "text",
        "label",
        positive_label="urgent",
        y_pred="y_pred",
        y_proba="y_proba",
        split_col="split",
    )

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(ray, "duplicates", _boom)
    with pytest.warns(RuntimeWarning, match="duplicates"):
        html_out = ray.report(include_embeddings=False, include_pos=False)

    assert "Section Failed" in html_out and "synthetic failure" in html_out
    assert "Model vs. Interpretable Baselines" in html_out  # later sections still ran
    assert "@media print" in html_out
    if inline_vega_bundle() is not None:
        assert "cdn.jsdelivr.net" not in html_out
    err = capsys.readouterr().err
    assert "[textray  1/" in err and "FAILED (RuntimeError" in err

    assert alt.theme.active == theme_before
    assert dict(alt.data_transformers.options) == transformer_options_before


def test_report_cdn_mode(ray_no_preds: tr.TextRay) -> None:
    html_out = ray_no_preds.report(
        include_embeddings=False, include_pos=False, inline_js=False, progress=False
    )
    assert "cdn.jsdelivr.net" in html_out


def test_charts_render_past_altair_row_limit() -> None:
    big = pd.DataFrame({"x": np.arange(6000), "y": np.arange(6000)})
    chart = apply_theme(alt.Chart(big).mark_point().encode(x="x:Q", y="y:Q"))
    spec = chart.to_dict()  # would raise MaxRowsError without our inline datasets
    assert sum(len(v) for v in spec["datasets"].values()) == 6000
    assert spec["config"]["font"].startswith("Inter")


def test_notebook_display_offline_default_and_altair_override(
    ray: tr.TextRay, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: list[object] = []
    fake_display = types.ModuleType("IPython.display")
    fake_display.display = shown.append  # type: ignore[attr-defined]
    fake_display.HTML = lambda s: ("HTML", s)  # type: ignore[attr-defined]
    fake_ipython = types.ModuleType("IPython")
    fake_ipython.display = fake_display  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_display)

    res = ray.summary()

    # Default renderer: single offline light-card HTML bundle (works in VS Code dark mode offline)
    res._ipython_display_()
    assert len(shown) == 1
    assert shown[0][0] == "HTML"  # type: ignore[index]
    card_html = str(shown[0][1])  # type: ignore[index]
    assert "background:#FFFFFF" in card_html
    assert "cdn.jsdelivr.net" not in card_html
    assert "window.vegaEmbed" in card_html

    # Explicit non-default Altair renderer (e.g. svg): delegates chart to Altair
    shown.clear()
    with alt.renderers.enable("svg"):
        res._ipython_display_()
    assert len(shown) == 2
    assert shown[0][0] == "HTML"  # type: ignore[index]
    assert "background:#FFFFFF" in str(shown[0][1])  # type: ignore[index]
    assert shown[1] is res.chart


def test_report_autoescapes_j2_and_compact_notebook_repr(tmp_path: object) -> None:
    from pathlib import Path

    df = pd.DataFrame(
        {
            "text": ["urgent outage critical"] * 10 + ["routine newsletter update"] * 10,
            "label": ["<b>urgent</b>"] * 10 + ["</script>routine"] * 10,
        }
    )
    r = tr.analyze(df, "text", "label", positive_label="<b>urgent</b>")
    out_file = Path(str(tmp_path)) / "audit.html"
    rep = r.report(out_file, include_embeddings=False, include_pos=False, progress=False)
    assert isinstance(rep, str)
    assert "<b>urgent</b>" not in rep
    assert "</script>routine" not in rep
    assert "&lt;b&gt;urgent&lt;/b&gt;" in rep
    assert "&lt;/script&gt;routine" in rep
    assert len(repr(rep)) < 300
    assert "Saved to" in rep._repr_html_() and "background:#FFFFFF" in rep._repr_html_()


def test_empty_vocab_and_two_row_edge_cases() -> None:
    df_empty = pd.DataFrame(
        {
            "text": ["the and or", "is was were", "", "   ", "the of to", "a an in"],
            "label": [1, 1, 1, 0, 0, 0],
        }
    )
    r = tr.analyze(df_empty, "text", "label")
    for method in ("decision_tree", "linear_drivers", "embedding_map"):
        res = getattr(r, method)()
        assert res.chart is None
        assert any(w.category == "Empty Vocabulary" for w in res.warnings)

    df_two = pd.DataFrame(
        {"text": ["urgent database outage", "routine newsletter update"], "label": [1, 0]}
    )
    r2 = tr.analyze(df_two, "text", "label")
    emb = r2.embedding_map(method="pca")
    assert emb.chart is not None and emb.metrics["docs_embedded"] == 2

    df_same = pd.DataFrame({"text": ["same exact text every row"] * 10, "label": [1] * 5 + [0] * 5})
    r3 = tr.analyze(df_same, "text", "label")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        emb_same = r3.embedding_map(method="pca")
    assert emb_same.chart is not None


def test_offline_sentence_transformer_prefers_local_files_only(
    ray: tr.TextRay, monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    from pathlib import Path

    calls: list[tuple[str, bool]] = []

    class FakeST:
        def __init__(self, model_name: str, local_files_only: bool = False) -> None:
            calls.append((model_name, local_files_only))
            if not local_files_only:
                raise ConnectionError("offline environment")

        def encode(
            self,
            texts: list[str],
            show_progress_bar: bool = False,
            normalize_embeddings: bool = False,
        ) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = FakeST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    # Local directory passed as pathlib.Path
    local_dir = Path(str(tmp_path)) / "all-MiniLM-L6-v2"
    local_dir.mkdir()
    res_path = ray.embedding_map(method="pca", model=local_dir, sample_n=20)
    assert res_path.chart is not None
    assert calls[-1] == (str(local_dir), True)

    # Cached model name string works offline via local_files_only=True
    res_cached = ray.embedding_map(method="pca", model="all-MiniLM-L6-v2", sample_n=20)
    assert res_cached.chart is not None
    assert calls[-1] == ("all-MiniLM-L6-v2", True)


def test_pos_works_without_spacy_or_nltk(ray: tr.TextRay, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "spacy", None)
    monkeypatch.setitem(sys.modules, "nltk", None)
    res = ray.pos_distribution(backend="auto")
    assert res.metrics["backend"] == "heuristic-fallback"
    with pytest.raises(ImportError, match=r"textray\[pos\]"):
        ray.pos_distribution(backend="spacy")


# ---------------------------------------------------------------------------
# doc_index must point back at the caller's DataFrame (df.loc[doc_index])
# ---------------------------------------------------------------------------


def _compact(text: str) -> str:
    return " ".join(str(text).split())


def _frames_with_awkward_index() -> dict[str, pd.DataFrame]:
    base = tr.make_leaky_dataset(n_samples=160, random_state=4)
    missing = base.copy()
    missing.loc[[2, 9, 40], "label"] = None  # rows dropped during validation
    ids = base.copy()
    ids.index = [f"TICKET-{k}" for k in range(5000, 5000 + len(ids))]
    shuffled = base.sample(frac=1.0, random_state=2)
    return {"missing_labels": missing, "string_index": ids, "shuffled": shuffled}


@pytest.mark.parametrize("case", ["missing_labels", "string_index", "shuffled"])
def test_doc_index_points_at_original_rows(case: str) -> None:
    df = _frames_with_awkward_index()[case]
    ray = tr.analyze(df, "text", "label", positive_label="urgent")

    issues = ray.label_issues(top_n=10).data
    for idx, snippet in zip(issues["doc_index"], issues["snippet"], strict=True):
        assert _compact(df.loc[idx, "text"]).startswith(snippet.rstrip("…"))

    dups = ray.duplicates().data
    assert not dups.empty
    for a, b, kind in zip(dups["doc_idx_a"], dups["doc_idx_b"], dups["match_type"], strict=True):
        if kind == "exact":
            assert _compact(df.loc[a, "text"]).lower() == _compact(df.loc[b, "text"]).lower()

    ctx = ray.context("august", n=6).data
    for idx, match in zip(ctx["doc_index"], ctx["match"], strict=True):
        assert match.lower() in df.loc[idx, "text"].lower()

    emb = ray.embedding_map(method="pca").data
    disp = ray.dispersion(terms=["august"]).data
    assert set(emb["doc_index"]) <= set(df.index)
    assert set(disp["doc_index"]) <= set(df.index)


def test_conflicting_docs_use_original_index() -> None:
    df = _dup_frame()
    df.index = [f"row-{k}" for k in range(len(df))]
    res = tr.analyze(df, "text", "label", positive_label="urgent").duplicates()
    assert sorted(res.extras["conflicting_docs"]["doc_index"]) == ["row-30", "row-31"]


def test_duplicate_index_labels_warn() -> None:
    df = tr.make_leaky_dataset(n_samples=60, random_state=0)
    df.index = [0] * len(df)
    with pytest.warns(UserWarning, match="duplicate labels"):
        tr.analyze(df, "text", "label", positive_label="urgent")


def test_string_doc_index_tooltips_are_not_numeric() -> None:
    df = tr.make_leaky_dataset(n_samples=120, random_state=0)
    df.index = [f"id-{k}" for k in range(len(df))]
    spec = tr.analyze(df, "text", "label", positive_label="urgent").label_issues().chart_spec()
    text = json.dumps(spec)
    assert '"field": "doc_index", "title": "Row (DataFrame index)", "type": "nominal"' in text


# ---------------------------------------------------------------------------
# context(n=...) returns n distinct rows, balanced across classes
# ---------------------------------------------------------------------------


def _context_ray(n_pos: int, n_neg: int) -> tr.TextRay:
    texts = [f"alpha outage {k}" for k in range(n_pos)] + [f"beta outage {k}" for k in range(n_neg)]
    labels = ["urgent"] * n_pos + ["normal"] * n_neg
    texts += [f"filler text {k}" for k in range(10)]
    labels += ["urgent", "normal"] * 5
    return tr.analyze(
        pd.DataFrame({"text": texts, "label": labels}), "text", "label", positive_label="urgent"
    )


@pytest.mark.parametrize(
    ("n_pos", "n_neg", "n", "want_pos", "want_neg"),
    [
        (5, 5, 1, 1, 0),  # odd row goes to the positive class
        (5, 5, 2, 1, 1),
        (5, 5, 5, 3, 2),
        (1, 9, 4, 1, 3),  # positive short -> negatives fill the gap
        (9, 0, 4, 4, 0),
        (2, 6, 10, 2, 6),  # fewer matches than n -> every match once, no repeats
    ],
)
def test_context_row_selection(
    n_pos: int, n_neg: int, n: int, want_pos: int, want_neg: int
) -> None:
    data = _context_ray(n_pos, n_neg).context("outage", n=n).data
    assert len(data) == want_pos + want_neg
    assert data["doc_index"].is_unique
    assert (data["class_label"] == "urgent").sum() == want_pos
    assert (data["class_label"] == "normal").sum() == want_neg


def test_context_rejects_non_positive_n(ray: tr.TextRay) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        ray.context("august", n=0)


# ---------------------------------------------------------------------------
# Decision tree cards: no overlap on bigger trees, no cut-off counts or terms
# ---------------------------------------------------------------------------


def _tree_cards(spec: dict) -> tuple[pd.DataFrame, float, float, float]:
    """Node-card rows plus (x_min, x_max, width) from a decision-tree chart spec."""
    for layer in spec["layer"]:
        if layer["encoding"].get("x2", {}).get("field") == "card_x1":
            rows = pd.DataFrame(spec["datasets"][layer["data"]["name"]])
            x_min, x_max = layer["encoding"]["x"]["scale"]["domain"]
            return rows, float(x_min), float(x_max), float(spec["width"])
    raise AssertionError("node card layer not found")


@pytest.mark.parametrize(("max_depth", "representation"), [(3, "count"), (4, "tfidf")])
def test_tree_cards_never_overlap(max_depth: int, representation: str) -> None:
    df = tr.make_leaky_dataset(n_samples=1500, random_state=3)
    ray = tr.analyze(df, "text", "label", positive_label="urgent")
    res = ray.decision_tree(max_depth=max_depth, representation=representation, min_samples_leaf=1)
    assert res.metrics["n_leaves"] >= 8  # big enough to have crowded the old layout
    cards, x_min, x_max, width = _tree_cards(res.chart_spec())
    to_px = width / (x_max - x_min)
    for _, row in cards.sort_values("card_x0").groupby("card_y0"):
        left = (row["card_x0"].to_numpy() - x_min) * to_px
        right = (row["card_x1"].to_numpy() - x_min) * to_px
        assert (left[1:] >= right[:-1] + 10).all()  # at least a 10px gap
        assert left.min() >= 0 and right.max() <= width


def test_tree_cards_show_full_counts_and_terms() -> None:
    df = tr.make_leaky_dataset(n_samples=1500, random_state=3)
    res = tr.analyze(df, "text", "label", positive_label="urgent").decision_tree()
    cards, *_ = _tree_cards(res.chart_spec())
    root = cards.loc[cards["depth"] == 0].iloc[0]
    assert root["card_line2"] == "n=1,500 (50% urgent)"
    splits = cards[~cards["is_leaf"]]
    assert all(
        line == f"'{t}'" for line, t in zip(splits["card_line1"], splits["split_term"], strict=True)
    )
    assert not cards["card_line1"].str.endswith("…").any()
    assert not cards["card_line2"].str.endswith("…").any()


def test_tree_cards_with_long_class_name() -> None:
    df = tr.make_leaky_dataset(n_samples=600, random_state=3)
    long_name = "needs_immediate_escalation"
    df["label"] = df["label"].map({"urgent": long_name, "routine": "routine"})
    res = tr.analyze(df, "text", "label", positive_label=long_name).decision_tree()
    spec = res.chart_spec()
    cards, *_ = _tree_cards(spec)
    assert cards["card_line2"].str.fullmatch(r"n=[\d,]+ \(\d+%\)").all()
    assert f"Card % = share of '{long_name}'" in json.dumps(spec["title"])
