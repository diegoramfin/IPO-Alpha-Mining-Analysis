# news project simple 2 — brain master catalog

Established: 2026-06-29

This index is refreshed during the checkpoint reconcile pass and by `brain_lint.py`.
Every brain page must appear here. Orphans (pages not listed here) are flagged as errors.

---

## Sources

- [[Inception handoff]] — the immutable birth record (identity, gates, outcome)
- [[README]] — project README (features, architecture, "What Was Removed")
- [[Data Leakage Analysis Report]] — leakage audit: GOOD/A, flags validation gaps
- [[High Accuracy Investigation Report]] — high accuracy is overfitting, not leakage
- [[PCA docs]] — STALE: PCA docs reference removed files
- [[FinBERT Deployment Strategy]] — production-rollout plan (not currently applicable)
- [[Dead Code Detection Guidelines]] — dead-code convention; STALE pipeline references

---

## Entities

- [[Data Pipeline]] — module — dataset builder + target construction (entry: `python -m src.features.data_pipeline`)
- [[ML Pipeline]] — module — training/eval pipeline (entry: `./run_pipeline.sh`)
- [[Model Factory]] — module — model configs + Optuna tuning (imports vs README discrepancy)
- [[Portfolio Management]] — module — Paleologo position sizing
- [[Feature Engineering PCA]] — module — PCA reduction (live impl supersedes stale docs)
- [[Performance Metrics]] — module — accuracy/F1/Sharpe utilities
- [[Market Features]] — module — technical indicators, all `.shift(1)`
- [[Sentiment Analysis]] — module — hybrid lexicon + FinBERT sentiment
- [[Text Features]] — module — advanced text features (overfitting source)
- [[Basic Text Features]] — module — basic text processing
- [[Deal Features]] — module — IPO/deal-specific features
- [[Data Validation]] — module — data-quality checks (gaps flagged)
- [[Model Evaluation]] — module — results analysis/comparison
- [[Visualization]] — module — plotting utilities
- [[Run Manager]] — module — run context + project root
- [[IO Utils]] — module — raw data discovery/readers
- [[Market Time Utils]] — module — session bounds (load-bearing for leakage guard)
- [[scikit-learn]] — dependency — core ML library
- [[XGBoost]] — dependency — optional model (LightGBM/CatBoost also in extra despite README)
- [[Optuna]] — dependency — hyperparameter tuning
- [[torch]] — dependency — optional, platform-conditional (predecessor: "problematic")
- [[FinBERT]] — tool — transformer sentiment model (optional)
- [[nltk]] — dependency — lexicon text processing
- [[numpy]] — dependency — core data stack (numpy/pandas/scipy)
- [[matplotlib]] — dependency — plotting library
- [[seaborn]] — dependency — statistical plotting library

---

## Concepts

- [[Walk-Forward Validation]] — pattern — non-overlapping temporal splits
- [[Temporal Feature Shifting]] — invariant — all rolling features `.shift(1)`
- [[Overnight News Window]] — invariant — `prev_close < timestamp < market_open`
- [[Target Variable Construction]] — domain — r_CO/r_OC/r_CC + 3-class bins
- [[Overfitting Risk]] — domain — 730 features / 1,025 samples; >70% accuracy = overfit
- [[Class Imbalance]] — domain — {0:560,1:203,2:262}; accuracy misleading
- [[Hybrid Sentiment Analysis]] — pattern — lexicon + FinBERT
- [[Paleologo Position Sizing]] — pattern — risk-parity sizing (25% vs 30% discrepancy)
- [[PCA Dimensionality Reduction]] — pattern — train-only PCA on embeddings
- [[Dead Code Discipline]] — convention — pipeline-aware dead-code removal

---

## Decisions

- [[Acceptance Gates Decision]] — accepted — leakage gate + no-regression on leak-free baseline
- [[Keep It Simple Decision]] — accepted — honor all 4 predecessor lessons; reconcile drift
- [[Research-only no production]] — accepted — research artifact, no prod contract
- [[Hold-out and floor decisions]] — accepted — final WF fold as hold-out; OOS floor deferred until baseline
- [[Max position 30 percent]] — accepted — 30% is correct, README's 25% is stale
