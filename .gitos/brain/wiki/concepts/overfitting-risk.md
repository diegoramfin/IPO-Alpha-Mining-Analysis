---
tags: [concept, performance, risk]
concept_type: domain
sources: [[High Accuracy Investigation Report]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Overfitting Risk

The dominant risk identified for this project: too many features for too
few samples, letting models memorize rather than generalize.

## How it works in this repo

- [[High Accuracy Investigation Report]]: 730 features for 1,025 samples
  (ratio 1:1.4; should be >=1:10, ideally 1:20+).
- Source: [[Text Features]] `build_all_advanced_features` with all flags on
  (TF-IDF + embeddings + clustering + prototypes + temporal novelty).
- Compounded by [[Class Imbalance]] ({0:560, 1:203, 2:262}) making raw
  accuracy misleading.
- Realistic 3-class expectations: accuracy 45-55%, F1 0.3-0.5, Sharpe
  0.5-1.5. **>70% accuracy signals overfitting.**

## Entities that implement or rely on this concept

[[Text Features]], [[Feature Engineering PCA]], [[Model Factory]],
[[Performance Metrics]]

## Known exceptions / deviations

- Mitigations recommended but not yet confirmed in place: aggressive PCA
  (n_components=50, variance 0.90), strong regularization (max_depth=3,
  min_samples_leaf=20), purged walk-forward, metric shift to weighted F1
  + Sharpe.

## Related decisions

[[Acceptance Gates Decision]]
