---
tags: [concept, pca, pattern]
concept_type: pattern
sources: [[PCA docs (SUMMARY / IMPLEMENTATION / QUICK_START)]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# PCA Dimensionality Reduction

Reducing the high-dimensional feature space (esp. embeddings) via PCA,
fit on train only to avoid leakage.

## How it works in this repo

- [[Feature Engineering PCA]] (`src/models/feature_engineering.py`):
  `PCAConfig` + `FeaturePCAReducer`. Default `n_components=0.95`
  (95% variance), applied to embeddings only to preserve interpretability
  of other features.
- Fit on training data only; one PCA per walk-forward split.
- [[High Accuracy Investigation Report]] recommends more aggressive
  settings (`n_components=50`, `variance_threshold=0.90`).

## Entities that implement or rely on this concept

[[Feature Engineering PCA]], [[ML Pipeline]], [[Text Features]]

## Known exceptions / deviations

- Current default (95% variance) may be too conservative given
  [[Overfitting Risk]]; aggressive settings recommended.

## Related decisions

[[Acceptance Gates Decision]]
