---
tags: [module, analysis, viz]
entity_type: module
maps_to: [src/analysis/visualization.py]
sources: [[README]]
created: 2026-06-29
updated: 2026-06-29
---

# Visualization

Plotting utilities for pipeline outputs.

## Responsibilities

- `plot_single_model_predictions` and other plotting helpers; writes to
  `data/runs/compare/<timestamp>/plots/`.

## Dependencies

[[matplotlib]], [[seaborn]]
