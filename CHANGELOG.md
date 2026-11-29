# Changelog

All notable changes to `textray` will be documented in this file.

## [0.1.1] - 2026-11-29

### Changed
- **Decluttered HTML report layout:** Moved all automated alerts (`Critical`, `Warning`, `Info`) into a single consolidated **All Alerts & Potential Issues** section at the end of the report (with a quick-jump link in the navigation bar), removing the warning stack from the top of the report and above individual charts.
- **Plain-language descriptions:** Rewrote all 16 diagnostic descriptions in clear, accessible everyday English explaining what each test checks and how to read each chart, with improved typography (`14px` body copy, comfortable line-height and measure).

## [0.1.0] - 2026-11-29

### Added
- Initial public release of `textray` for binary text classification diagnostics and leakage auditing.
- Cohesive stateful `TextRay` analyzer (`textray.analyze(...)`) and unified `DiagnosticResult` objects with offline VS Code / Jupyter rendering and dark-mode safe light cards.
- Lexical & Yellowbrick-inspired Altair visualizers: `dividing_terms` (Fightin' Words `log_odds`, `tfidf`, `counts`, `chi2`, `pmi` with diverging bars & non-overlapping Scattertext-style scatter), `term_frequency`, `dispersion` (`corpus` & `document` modes), `word_correlation` (`all` & `diff` modes), `pos_distribution`, and `context` (KWIC).
- Stopword presets (`"short"`, `"english"`, `"long"`, `None`, or custom list) plus per-call `stopwords=` override on `dividing_terms()`.
- Artifact & leakage auditing: `surface_audit` (fast structural extraction + metadata-only canary CV), `pattern_audit` (precision date/month regexes, page numbers, IDs, headers/footers), `shortcut_ablation`, and `duplicates` (analytical exact counts + TF-IDF near-duplicates, `flag_conflicts=True`, `extras["conflicting_docs"]`, and cross-split leakage).
- Interpretable surrogates: custom Altair `decision_tree` (auto-sized non-overlapping rounded cards) and version-aware L1/L2 `linear_drivers`.
- Interactive 2D `embedding_map` (UMAP / t-SNE / PCA) supporting `tfidf-svd` (default, no downloads), local/cached Sentence-Transformers (`local_files_only=True` offline support + `pathlib.Path`), precomputed embeddings, `percent_rows_embed`, optional quantile outlier trimming, and interactive click-to-isolate class legend (including marginal density view).
- Optional model error diagnostics (`error_analysis`, `label_issues`, `model_vs_baseline`) with shared leak-free `BaselineCache` and automatic non-training `eval_splits` scoring when `split_col` is provided.
- Self-contained offline HTML `report()` (via embedded Vega JS from `vl-convert-python`, print CSS, error-isolated section cards, full HTML/script escaping, progress logging, and compact `ReportHTML` notebook summary card).
- Preserves original DataFrame index labels in `doc_index` / `doc_idx_a` / `doc_idx_b` across all diagnostics.
- Built-in synthetic benchmark generator `make_leaky_dataset()`.
