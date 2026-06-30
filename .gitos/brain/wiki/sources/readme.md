---
tags: [core, docs]
source_type: readme
sources: [README.md]
created: 2026-06-29
updated: 2026-06-29
---

# README.md

## Summary

The project's root README. Describes a "production-ready" ML pipeline that
analyzes news sentiment and market data to generate trading signals using 5
optimized models. Documents features, install (UV), quick start, model
performance table, architecture, output structure, configuration, and a
"What Was Removed" simplification log.

## Key facts

- **Task:** 3-class categorical prediction of intraday stock returns
  (0: <-2%, 1: -2..+2%, 2: >+2%). Features = news sentiment, technical
  indicators, market data. Evaluation = Sharpe, accuracy, F1 with
  walk-forward validation.
- **5 production models claimed:** LogisticRegression, GradientBoosting,
  HistGradientBoosting, RandomForest, XGBoost.
- **Entry points:** `python -m src.features.data_pipeline` (build dataset),
  `./run_pipeline.sh` (production pipeline), `./run_eda_pipeline.sh` (EDA).
- **Sentiment:** hybrid lexicon + FinBERT.
- **Feature selection:** PCA at 95% variance explained.
- **Hyperparameter tuning:** Optuna, 3 trials per model (configurable).
- **Walk-forward:** 3 temporal validation splits.
- **Position sizing:** Paleologo risk parity, 25% max position (README) /
  30% max (code `PaleologoConfig.max_position_size`).
- **Outputs:** `data/runs/compare/<timestamp>/` with
  `multi_model_comparison.csv`, `run.log`, `plots/`.
- **Removed (per README):** GMM, LightGBM & CatBoost, ExtraTrees/AdaBoost/MLP,
  dual pipeline, dead code.
- **DISCREPANCY:** README claims ExtraTrees/AdaBoost/MLP were removed, but
  `src/models/model_factory.py` still imports `ExtraTreesClassifier`,
  `AdaBoostClassifier`, `MLPClassifier`, `DecisionTreeClassifier`, and
  attempts a torch GRU import. The "5 production models" claim does not
  match the code's import surface — needs reconciliation.

## Entities mentioned

[[Data Pipeline]], [[ML Pipeline]], [[Model Factory]], [[Market Features]],
[[Sentiment Analysis]], [[Portfolio Management]], [[Feature Engineering PCA]],
[[Run Manager]], [[XGBoost]], [[FinBERT]]

## Concepts covered

[[Walk-Forward Validation]], [[Hybrid Sentiment Analysis]],
[[Paleologo Position Sizing]], [[PCA Dimensionality Reduction]],
[[Overfitting Risk]]

## Open questions / action items

- Reconcile README's "5 models / removed ExtraTrees/AdaBoost/MLP" claim with
  `model_factory.py` imports — file a work-order.
- Reconcile max-position 25% (README) vs 30% (code).
