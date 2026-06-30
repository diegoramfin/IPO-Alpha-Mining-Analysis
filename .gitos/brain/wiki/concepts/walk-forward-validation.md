---
tags: [concept, validation, pattern]
concept_type: pattern
sources: [[Data Leakage Analysis Report], [High Accuracy Investigation Report]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Walk-Forward Validation

The project's temporal-validation discipline: train/val/test on
non-overlapping, chronologically ordered periods to prevent look-ahead
bias. This is the core defense against time-series leakage.

## How it works in this repo

- `_walk_forward_splits()` in [[ML Pipeline]] (`src/models/pipeline.py`)
  produces non-overlapping half-year periods, e.g.:
  - Split 1: 2023H1 train -> 2023H2 val -> 2024H1 test
  - Split 2: 2023H2 train -> 2024H1 val -> 2024H2 test
  - Split 3: 2024H1 train -> 2024H2 val -> 2025H1 test
- PCA is fit per-split on train only (see [[Feature Engineering PCA]]).
- [[High Accuracy Investigation Report]] recommends adding a purge buffer
  (5 days) between splits for more robust validation.

## Entities that implement or rely on this concept

[[ML Pipeline]], [[Feature Engineering PCA]], [[Model Factory]]

## Known exceptions / deviations

- No purge buffer between splits currently (recommended addition).

## Related decisions

[[Acceptance Gates Decision]]
