---
tags: [module, features, text]
entity_type: module
maps_to: [src/features/basic_text_features.py]
sources: [[Data Pipeline]]
created: 2026-06-29
updated: 2026-06-29
---

# Basic Text Features

Basic text processing for news headlines.

## Responsibilities

- `build_structured_text_features`, `extract_offering_price` — consumed by
  [[Data Pipeline]] alongside the advanced [[Text Features]].

## Distinction from [[Text Features]]

This module handles BASIC structured text processing (offering price
extraction, simple structured fields). [[Text Features]] is the ADVANCED
builder (`build_all_advanced_features`: TF-IDF, embeddings, clustering,
prototypes, temporal novelty) and the source of the feature explosion
flagged in [[High Accuracy Investigation Report]]. The two are distinct
modules with disjoint responsibilities.
