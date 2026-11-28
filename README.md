# textray

**X-ray diagnostics, leakage auditing, and interactive Altair visualizations for binary text classification.**

`textray` is a one-stop Python diagnostic toolkit for NLP practitioners and data scientists. Give it a `pandas.DataFrame` with your text column and binary labels (plus optional model predictions `y_pred` / `y_proba`), and immediately uncover:

- **What lexically separates your classes** (unigrams, bigrams, trigrams via Fightin' Words log-odds, TF-IDF, counts, chi-squared, and PMI)
- **Hidden leakage and spurious shortcuts** (date imbalances like `"August"`, PDF page numbers, headers/footers, document-length bias, metadata-only canary AUC, and feature-masking ablations)
- **Yellowbrick-inspired text visualizations rebuilt natively in interactive Altair** (token frequency distributions, lexical dispersion across corpus order and document position, word co-occurrence heatmaps, POS tag distributions, UMAP & t-SNE maps)
- **Interpretable surrogate splits** (clean shallow decision trees & sparse linear drivers with one-parameter `exclude_terms` ablation)
- **Semantic embedding overlap & outliers** (interactive 2D UMAP/t-SNE/PCA with click-legend class isolation, Sentence-Transformers support, automatic TF-IDF+SVD fallback, and quantile outlier trimming)
- **Model error slicing & suspected label noise** (FP/FN trigger terms, high-confidence label disagreements, and model-vs-baseline benchmarks)
- **Self-contained interactive HTML reports** ready to share with stakeholders or attach to model reviews.

---

## Installation

```bash
pip install textray
```

With optional neural embedding & UMAP support (`sentence-transformers` + `umap-learn`):

```bash
pip install "textray[embeddings]"
```

With static PNG/SVG chart export (`vl-convert-python`) or everything:

```bash
pip install "textray[all]"
```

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
)

# 1. Corpus health, class balance & row-order stability
ray.summary()

# 2. Diverging unigrams, bigrams & trigrams (Fightin' Words log-odds, TF-IDF, counts, chi2, PMI)
ray.dividing_terms(ngrams=(1, 2, 3), metric="log_odds", view="both")

# 3. Inspect any suspicious term directly in context (KWIC)
ray.context("august", n=10)

# 4. Hunt for non-semantic leakage & shortcuts
ray.surface_audit()       # Metadata-only canary ROC-AUC + feature shifts
ray.pattern_audit()       # Dates, years, page numbers, IDs + header/footer tokens
ray.shortcut_ablation()   # CV ROC-AUC drop when masking dates, digits, headers, or top-K terms
ray.duplicates()          # Exact/near duplicates, opposite-label conflicts, split leaks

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
    model="all-MiniLM-L6-v2",       # any sentence-transformers model, or "tfidf-svd"
    outlier_quantile=0.05,          # trim furthest 5% outliers (stored in res.extras["outliers"])
    show_density=True,
)

# 8. Optional model error & label noise diagnostics
ray.error_analysis()
ray.label_issues()
ray.model_vs_baseline()

# 9. Export everything into one self-contained interactive HTML report
ray.report("diagnostic_report.html")
```

Every method returns a unified `DiagnosticResult` that renders directly in Jupyter notebooks and exposes:

- `res.chart` — interactive `altair.Chart`
- `res.data` — tidy `pandas.DataFrame` backing the chart
- `res.metrics` — `dict` of key scalar summary metrics
- `res.warnings` — list of structured `DiagnosticWarning` leakage/artifact alerts
- `res.extras` — auxiliary DataFrames (e.g., trimmed outliers, header/footer tables, leaf rules)
- `res.save("chart.html" | "spec.json" | "table.csv" | "chart.png")`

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
| | `pos_distribution()` | Universal POS tag comparison via spaCy / NLTK |
| **Leakage & Artifacts** | `surface_audit()` | Length, digits, casing, punctuation shifts + CV metadata-only canary AUC |
| | `pattern_audit()` | Regex artifact prevalence (dates, years, page numbers, IDs, URLs) + header/footer check |
| | `shortcut_ablation()` | CV ROC-AUC sensitivity when masking dates, digits, boundaries, or top-K terms |
| | `duplicates()` | Exact & TF-IDF cosine near-duplicates, label conflicts, and cross-split leakage |
| **Surrogates** | `decision_tree()` | Shallow interpretable Altair node-link tree with hover snippets & rules table |
| | `linear_drivers()` | L1/L2 regularized logistic regression term weights |
| **Embeddings** | `embedding_map()` | Interactive 2D UMAP/t-SNE/PCA with click-legend class isolation, outlier trimming & k-NN purity |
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
