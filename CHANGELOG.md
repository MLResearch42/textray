# Changelog

All notable changes to `textray` will be documented in this file.

## [Unreleased]

### Fixed
- `decision_tree()` chart: node cards no longer overlap on trees with 8+ leaves, and labels are no longer cut off. Each card is sized to its own text, rows are spaced so neighbouring cards keep a gap, and wide trees scroll sideways instead of being squeezed into 920 px. Split cards show the full term; counts are exact (`n=1,500 (50% urgent)`). Long positive-class names are left off the cards (`n=1,500 (50%)`) and named in the subtitle.
- `doc_index` (and `doc_idx_a` / `doc_idx_b` in `duplicates()`) now hold the index labels of your own DataFrame, so `df.loc[res.data["doc_index"]]` returns the right rows. Previously they were positions after rows with missing labels were dropped and the index was reset, so they pointed at the wrong document (or raised `KeyError`) whenever labels were missing or the frame had a custom or shuffled index. Applies to `label_issues`, `duplicates` (incl. `extras["conflicting_docs"]`), `context`, `dispersion` and `embedding_map`. A `UserWarning` is raised if the index has duplicate labels.
- `context(term, n)` returns exactly `n` distinct documents (or every match if fewer): `n=1` used to return 2 rows, and a document could be listed twice when one class had few matches. Odd `n` gives the extra row to the positive class; `n < 1` raises `ValueError`.
- `duplicates()`: counts and warnings now cover every pair. Previously `max_pairs` was applied while pairs were still being found, so label conflicts beyond the cap were missed (the critical warning could fail to fire) and exact-pair counts were capped.
- HTML reports and `DiagnosticResult.save(".html")`: chart data is escaped before going into `<script>`, so a document containing `</script>` can no longer inject markup or script.
- `dividing_terms(metric="tfidf")`: bigrams/trigrams that span a removed stopword no longer score 0; TF-IDF is now built from the same count matrix.
- `linear_drivers(penalty="l1")` silently fitted L2 on scikit-learn < 1.8; the penalty argument now follows the installed version.
- The "months" pattern no longer matches ordinary words ("you may proceed", "a protest march"); "may"/"march" and short forms only count next to a day number or year. The no-dates ablation uses the same patterns.
- `error_analysis()` no longer crashes when both FP and FN term tables are empty.
- `pos_distribution()`: a failed NLTK download is no longer treated as success.
- HTML report Jinja2 autoescaping: enabled `autoescape=True` for `report.html.j2` (previously `select_autoescape(["html", "xml"])` skipped `.j2` files, leaving class labels and warning text unescaped in HTML).
- `decision_tree()`, `linear_drivers()`, and `embedding_map()` now return graceful empty results with a warning instead of raising `ValueError: empty vocabulary` when all tokens are filtered out.
- `embedding_map()` no longer crashes with `n_neighbors > n_samples_fit` on 2-row datasets or emits `TruncatedSVD` divide-by-zero warnings on identical documents.
- VS Code / Jupyter rendering: `_header_html()` and `_render_table_html()` now render inside explicit light cards so titles and tables remain legible in VS Code Dark Theme; `_ipython_display_()` uses the bundled offline Vega JS when `alt.renderers.active == "default"` (so interactive charts work offline in VS Code cells) while respecting any explicit non-default Altair renderer.
- `report()` returns a `ReportHTML(str)` subclass that displays a compact summary card in VS Code / Jupyter cells instead of printing ~1 MB of raw HTML/JavaScript.
- `embedding_map()` accepts `pathlib.Path` local model folders and tries `SentenceTransformer(..., local_files_only=True)` first so downloaded/cached models work reliably offline without hitting Hugging Face Hub.

### Changed
- Reports embed the Vega JavaScript (via `vl-convert-python`, now a core dependency) and render offline. `report(inline_js=False)` restores CDN loading.
- `report()` prints per-section progress (`progress=False` to silence) and shows a failing section as an error card instead of aborting.
- `model_vs_baseline()` and `error_analysis()` score predictions on non-training rows when `split_col` is set (`eval_splits=` to choose).
- The TF-IDF baseline and metadata canary are computed once per `TextRay` and shared by `shortcut_ablation`, `label_issues`, `surface_audit` and `model_vs_baseline`, so all sections report the same baseline AUC.
- `embedding_map()` embeds only the sampled rows; new `percent_rows_embed`. The default model is now `"tfidf-svd"` (no download) and `outlier_quantile` defaults to 0.
- spaCy and NLTK moved to the optional `[pos]` extra.
- Creating a `TextRay` no longer changes Altair's global theme or row limit; charts carry their own styling and data. In Jupyter, charts render through Altair's own renderer.
- `extract_surface_features()` is about 6x faster on long documents.
- The label-issues histogram is pre-binned (25 rows instead of one per document).

### Added
- `stopwords="short"` and `stopwords="long"` presets, plus a per-call `stopwords=` override on `dividing_terms()`.
- `duplicates(flag_conflicts=True)` and `extras["conflicting_docs"]` listing every document in a contradictory pair.

## [0.1.0] - 2026-11-28

### Added
- Initial release of `textray` for binary text classification diagnostics and leakage auditing.
- Cohesive stateful `TextRay` analyzer (`textray.analyze(...)`) and unified `DiagnosticResult` objects.
- Lexical & Yellowbrick-inspired Altair visualizers: `dividing_terms` (log-odds, TF-IDF, counts, chi2, PMI + bars/scatter), `term_frequency`, `dispersion` (corpus & document modes), `word_correlation` (all & class-diff modes), `pos_distribution`, and `context` (KWIC).
- Artifact & leakage auditing: `surface_audit` (metadata-only canary CV), `pattern_audit` (dates, numbers, headers/footers), `shortcut_ablation`, and `duplicates` (exact, near-duplicate, cross-class conflicts, split leakage).
- Interpretable surrogates: custom Altair `decision_tree` and `linear_drivers`.
- Interactive 2D `embedding_map` (UMAP / t-SNE / PCA) supporting Sentence-Transformers models, precomputed embeddings, TF-IDF+SVD fallback, and automatic outlier trimming.
- Optional model error diagnostics: `error_analysis`, `label_issues`, and `model_vs_baseline`.
- Self-contained interactive HTML diagnostic `report()` export and synthetic `make_leaky_dataset()` generator.
