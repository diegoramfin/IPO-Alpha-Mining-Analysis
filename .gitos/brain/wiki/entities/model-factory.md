---
tags: [module, models, core]
entity_type: module
maps_to: [src/models/model_factory.py]
sources: [[README]], [[High Accuracy Investigation Report]]
created: 2026-06-29
updated: 2026-06-29
---

# Model Factory

Multi-model comparison framework. Defines model configurations, training
utilities, Optuna hyperparameter tuning, threshold optimization, and an
ensemble model.

## Responsibilities

- Provide `get_model_configs()`, `train_single_model()`, `predict_with_model()`.
- `optimize_model()` (Optuna) and `optimize_threshold()`.
- `EnsembleModel` and `ModelConfig` / `OptunaConfig` dataclasses.

## Key interfaces / contracts

- Configs feed [[ML Pipeline]] which iterates models under walk-forward.

## Dependencies

[[scikit-learn]], [[Optuna]], [[Performance Metrics]]; optional [[torch]]
for a GRU path (guarded by try/except import).

## Known constraints / invariants

- **DISCREPANCY:** [[README]] claims 5 production models
  (LogisticRegression, GradientBoosting, HistGradientBoosting,
  RandomForest, XGBoost) and that ExtraTrees/AdaBoost/MLP were removed.
  This module STILL imports `ExtraTreesClassifier`, `AdaBoostClassifier`,
  `MLPClassifier`, `DecisionTreeClassifier`, and attempts a torch GRU
  import. The active config set vs. the import surface needs
  reconciliation (see open WO).

## Related decisions

[[Keep It Simple Decision]]
