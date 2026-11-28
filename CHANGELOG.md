# Changelog

All notable changes to `textray` will be documented in this file.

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
