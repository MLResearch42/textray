# textray

**X-ray diagnostics, leakage auditing, and interactive Altair visualizations for binary text classification.**

`textray` is a one-stop Python diagnostic toolkit for NLP practitioners and data scientists. Give it a `pandas.DataFrame` with your text column and binary labels (plus optional model predictions `y_pred` / `y_proba`), and immediately uncover:

- **What lexically separates your classes** (unigrams, bigrams, trigrams via Fightin' Words log-odds, TF-IDF, counts, chi-squared, and PMI)
- **Hidden leakage and spurious shortcuts** (date imbalances like `"August"`, PDF page numbers, headers/footers, document-length bias, metadata-only canary AUC, and feature-masking ablations)
- **Yellowbrick-inspired text visualizations rebuilt natively in interactive Altair** (token frequency distributions, lexical dispersion across corpus order and document position, word co-occurrence heatmaps, POS tag distributions, UMAP & t-SNE maps)
- **Interpretable surrogate splits** (clean shallow decision trees & sparse linear drivers with one-parameter `exclude_terms` ablation)
- **Semantic embedding overlap & outliers** (interactive 2D UMAP/t-SNE/PCA with click-legend class isolation; TF-IDF+SVD embeddings by default, Sentence-Transformers optional, optional quantile outlier trimming)
- **Model error slicing & suspected label noise** (FP/FN trigger terms, high-confidence label disagreements, and model-vs-baseline benchmarks)
- **Self-contained interactive HTML reports** that work offline (the chart JavaScript is embedded), ready to share with stakeholders or attach to model reviews.

---

## Installation

```bash
pip install textray
```

The core install has no downloads at run time: reports embed their chart JavaScript, and
embeddings default to TF-IDF + SVD.

Optional extras:

```bash
pip install "textray[embeddings]"   # sentence-transformers + umap-learn
pip install "textray[pos]"          # spaCy + NLTK part-of-speech taggers
pip install "textray[all]"          # everything
```

Without `[pos]`, `pos_distribution()` falls back to a small built-in tagger. spaCy's
`en_core_web_sm` model is not on PyPI; install it with `python -m spacy download en_core_web_sm`
(or its wheel file on an offline machine).

---

## Quickstart

```python
import textray as tr

# Try on the built-in synthetic dataset with planted date/footer/length leakage
df = tr.make_leaky_dataset(n_samples=400)

ray = tr.analyze(
    df,
    text_col="text",
    label_col="label",
    positive_label="urgent",
    y_pred="y_pred",      # optional
    y_proba="y_proba",    # optional
    split_col="split",    # optional (checks train/test duplicate leakage)
    stopwords="english",  # "short", "english" (default), "long", None, or your own list
)

# 1. Corpus health, class balance & row-order stability
ray.summary()

# 2. Diverging unigrams, bigrams & trigrams (Fightin' Words log-odds, TF-IDF, counts, chi2, PMI)
ray.dividing_terms(ngrams=(1, 2, 3), metric="log_odds", view="both")
ray.dividing_terms(metric="tfidf", stopwords="short")  # override the stopword list per call

# 3. Inspect any suspicious term directly in context (KWIC)
ray.context("august", n=10)

# 4. Hunt for non-semantic leakage & shortcuts
ray.surface_audit()       # Metadata-only canary ROC-AUC + feature shifts
ray.pattern_audit()       # Dates, years, page numbers, IDs + header/footer tokens
ray.shortcut_ablation()   # CV ROC-AUC drop when masking dates, digits, headers, or top-K terms
ray.duplicates()          # Exact/near duplicates, opposite-label conflicts, split leaks
                          # (contradictory docs listed in res.extras["conflicting_docs"])

# 5. Interpretable tree & linear surrogates ("peel the onion" via exclude_terms)
ray.decision_tree(max_depth=3)
ray.decision_tree(max_depth=3, exclude_terms=["august", "internal escalation"])
ray.linear_drivers(penalty="l1")

# 6. Yellowbrick-inspired Altair text visualizers
ray.term_frequency(compare_stopwords=True)
ray.dispersion(terms=["august", "page", "outage"], mode="document")
ray.word_correlation(mode="diff")
ray.pos_distribution()

# 7. Interactive 2D semantic embedding map (click legend to isolate classes)
ray.embedding_map(
    method="umap",                  # "umap", "tsne", or "pca"
    model="tfidf-svd",              # default; or a sentence-transformers name / local path
    percent_rows_embed=20,          # embed a stratified 20% of rows (default: up to sample_n=5000)
    outlier_quantile=0.0,           # default 0; e.g. 0.05 hides the furthest 5% (res.extras["outliers"])
    show_density=True,
)

# 8. Optional model error & label noise diagnostics
ray.error_analysis()
ray.label_issues()
ray.model_vs_baseline()          # with split_col, scored on non-training rows only
ray.model_vs_baseline(eval_splits=["test"])

# 9. Export everything into one self-contained interactive HTML report.
#    Prints progress per section; a section that fails becomes an error card.
ray.report("diagnostic_report.html")
```

Every method returns a unified `DiagnosticResult` that renders directly in Jupyter notebooks and exposes:

- `res.chart` — interactive `altair.Chart`
- `res.data` — tidy `pandas.DataFrame` backing the chart
  (`doc_index` columns hold your DataFrame's index labels, so `df.loc[res.data["doc_index"]]` returns the original rows)
- `res.metrics` — `dict` of key scalar summary metrics
- `res.warnings` — list of structured `DiagnosticWarning` leakage/artifact alerts
- `res.extras` — auxiliary DataFrames (e.g., trimmed outliers, header/footer tables, leaf rules)
- `res.save("chart.html" | "spec.json" | "table.csv" | "chart.png")`

textray's charts carry their own styling and data, so using textray never changes your global
Altair theme or row limit. To use the textray look on your own charts, call
`textray.visuals.register_theme(enable=True)`.

### VS Code Code Cells & Offline Environments

- **Zero-internet interactive charts in VS Code:** By default in Jupyter / VS Code notebooks and `# %%` Interactive Window cells, `DiagnosticResult` renders inside a self-contained light card (legible in both Dark and Light VS Code themes) using the bundled offline Vega/Vega-Lite JavaScript from `vl-convert-python`—no CDN or internet access required.
- **Custom Altair renderers:** If you prefer static SVG/PNG output (e.g. for smaller saved `.ipynb` files or untrusted workspaces), call `alt.renderers.enable("svg")` or `alt.renderers.enable("png")`; `textray` automatically respects any non-default Altair renderer.
- **Offline Sentence-Transformers:** Pass either a local folder path (`model="/path/to/all-MiniLM-L6-v2"` or a `pathlib.Path`) or a locally cached model name; `textray` tries `local_files_only=True` first so it never blocks on Hugging Face Hub checks.

---

## Complete Diagnostic API

| Category | Method | Description |
| :--- | :--- | :--- |
| **Overview** | `summary()` | Class balance, empty/short docs, vocabulary Jaccard overlap, row-order drift |
| | `context(term)` | Balanced Key-Word-In-Context (KWIC) concordance table |
| **Lexical & Yellowbrick** | `dividing_terms()` | Unigram/bigram/trigram diverging bars & Scattertext-style scatter (`log_odds`, `tfidf`, `counts`, `chi2`, `pmi`) |
| | `term_frequency()` | Token frequency distribution by class and raw vs stopword-filtered |
| | `dispersion()` | Lexical dispersion across corpus row order (`corpus`) or 0–100% document position (`document`) |
| | `word_correlation()` | Co-occurrence correlation heatmap (`all`) or Positive-minus-Negative shift (`diff`) |
| | `pos_distribution()` | Universal POS tag comparison via spaCy / NLTK (`textray[pos]`) or a built-in fallback |
| **Leakage & Artifacts** | `surface_audit()` | Length, digits, casing, punctuation shifts + CV metadata-only canary AUC |
| | `pattern_audit()` | Regex artifact prevalence (dates, years, page numbers, IDs, URLs) + header/footer check |
| | `shortcut_ablation()` | CV ROC-AUC sensitivity when masking dates, digits, boundaries, or top-K terms |
| | `duplicates()` | Exact & TF-IDF cosine near-duplicates, label conflicts, and cross-split leakage |
| **Surrogates** | `decision_tree()` | Shallow interpretable Altair node-link tree with hover snippets & rules table |
| | `linear_drivers()` | L1/L2 regularized logistic regression term weights |
| **Embeddings** | `embedding_map()` | Interactive 2D UMAP/t-SNE/PCA with click-legend class isolation, optional outlier trimming & k-NN purity |
| **Model & Errors** | `error_analysis()` | TP/FP/TN/FN breakdown, confidence histograms & FP/FN trigger terms |
| | `label_issues()` | High-confidence label disagreements (works with `y_proba` or CV baseline) |
| | `model_vs_baseline()` | Benchmarks your model against metadata canary, BoW, and TF-IDF baselines |
| **Reporting** | `report(path)` | Full self-contained interactive HTML report with executive Red Flags scorecard |

---

## Development

```bash
git clone https://github.com/MLResearch42/textray.git
cd textray
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv run mypy src/textray
```

## License

MIT — see [LICENSE](LICENSE).
