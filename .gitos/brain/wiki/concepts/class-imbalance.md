---
tags: [concept, performance, domain]
concept_type: domain
sources: [[High Accuracy Investigation Report]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Class Imbalance

The target classes are not balanced, which makes raw accuracy a misleading
metric.

## How it works in this repo

- Distribution {0: 560, 1: 203, 2: 262} — class 1 (Neutral) is only 19.8%.
- Models can score high accuracy by predicting extremes (0 or 2).
- [[ML Pipeline]] uses `compute_sample_weight` to handle imbalance during
  training.

## Entities that implement or rely on this concept

[[ML Pipeline]], [[Model Factory]], [[Performance Metrics]]

## Known exceptions / deviations

- [[High Accuracy Investigation Report]] recommends dropping raw accuracy
  as the primary metric in favor of weighted F1, balanced accuracy,
  per-class precision/recall, and Sharpe of strategy returns.

## Related decisions

[[Acceptance Gates Decision]]
