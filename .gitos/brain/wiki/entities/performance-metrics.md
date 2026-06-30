---
tags: [module, models, metrics]
entity_type: module
maps_to: [src/models/performance_metrics.py]
sources: [[High Accuracy Investigation Report]]
created: 2026-06-29
updated: 2026-06-29
---

# Performance Metrics

Performance-calculation utilities for model and strategy evaluation.

## Responsibilities

- `summarize_returns`, `calculate_confusion_matrix`,
  `classification_to_strategy_returns`, `calculate_accuracy`,
  `calculate_f1_score`, `calculate_precision`, `calculate_recall`.

## Key interfaces / contracts

- Consumed by [[ML Pipeline]] and [[Model Evaluation]].

## Known constraints / invariants

- [[High Accuracy Investigation Report]] warns raw `calculate_accuracy` is
  misleading under [[Class Imbalance]]; primary metric should shift to
  weighted F1 + Sharpe of strategy returns.

## Related decisions

[[Acceptance Gates Decision]]
