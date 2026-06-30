---
tags: [module, models, pca]
entity_type: module
maps_to: [src/models/feature_engineering.py]
sources: [[PCA docs (SUMMARY / IMPLEMENTATION / QUICK_START)]]
created: 2026-06-29
updated: 2026-06-29
---

# Feature Engineering PCA

PCA dimensionality reduction with train-only fitting to prevent leakage.
The LIVE implementation that supersedes the stale `dimensionality_reduction.py`
referenced in the PCA docs.

## Responsibilities

- `PCAConfig`: `n_components=0.95` (default), `apply_to_embeddings=True`,
  `apply_to_all_features=False`, `whiten=False`, `random_state=42`.
- `FeaturePCAReducer`: separate PCA for embeddings vs. other features to
  preserve interpretability of non-embedding features.

## Key interfaces / contracts

- Fit on training data only; transform val/test with the fitted PCA. One
  PCA per walk-forward split (see [[Walk-Forward Validation]]).

## Dependencies

[[scikit-learn]], [[numpy]], [[pandas]]

## Known constraints / invariants

- Must remain train-only-fit to honor [[Acceptance Gates Decision]].
- [[High Accuracy Investigation Report]] recommends more aggressive
  settings (`n_components=50`, `variance_threshold=0.90`) to combat
  [[Overfitting Risk]].

## Related decisions

[[Acceptance Gates Decision]]
