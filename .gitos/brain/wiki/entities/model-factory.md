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

- The active models in `get_model_configs()` are exactly the README's 5:
  LogisticRegression, GradientBoosting, HistGradientBoosting,
  RandomForest, and optionally XGBoost (guarded by `HAS_XGBOOST`).
- **WO-004 resolved (2026-06-29):** dead imports (ExtraTrees, AdaBoost,
  MLP, DecisionTree), dead torch/GRU imports, dead `TwoStageModel` class,
  and dead `create_model_from_params` function were removed. The latent
  `IsotonicRegression` missing-import bug was fixed (it was used but
  never imported — would crash on the `calibrate=True` path).
- `IsotonicRegression` is now imported; the calibration code path is safe
  to use.

## Related decisions

[[Keep It Simple Decision]]
