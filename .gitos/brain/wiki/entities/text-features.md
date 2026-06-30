---
tags: [module, features, text]
entity_type: module
maps_to: [src/features/text_features.py]
sources: [[High Accuracy Investigation Report]]
created: 2026-06-29
updated: 2026-06-29
---

# Text Features

Advanced text feature builder (`build_all_advanced_features`). The primary
source of the feature explosion flagged in [[High Accuracy Investigation Report]].

## Responsibilities

- TF-IDF features, sentence-transformer embeddings, clustering features,
  prototype features, temporal-novelty features — all toggleable.

## Key interfaces / contracts

- `build_all_advanced_features(df, include_tfidf, include_embeddings,
  include_clustering, include_prototypes, include_temporal_novelty)`.
- With all flags on, contributes the bulk of the ~730 features / 1,025
  samples ratio that drives [[Overfitting Risk]].

## Dependencies

[[scikit-learn]], optional [[torch]] / sentence-transformers

## Known constraints / invariants

- High-dimensional output is the overfitting root cause per
  [[High Accuracy Investigation Report]]. Aggressive PCA
  ([[Feature Engineering PCA]]) and/or feature pruning is required.
- Distinct from [[Basic Text Features]] (basic structured text), which is
  not a source of feature explosion.

## Related decisions

[[Keep It Simple Decision]]
