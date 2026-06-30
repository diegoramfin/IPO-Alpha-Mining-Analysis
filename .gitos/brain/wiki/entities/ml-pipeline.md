---
tags: [module, models, core]
entity_type: module
maps_to: [src/models/pipeline.py]
sources: [[README]], [[Data Leakage Analysis Report]]
created: 2026-06-29
updated: 2026-06-29
---

# ML Pipeline

The production training + evaluation pipeline. Trains the model ensemble
under walk-forward validation, applies PCA, computes performance metrics,
runs Paleologo position sizing, and writes comparison outputs. Entry point
`./run_pipeline.sh`.

## Responsibilities

- Define `_model_features()` — exclude targets, metadata, and raw price
  data from the feature set (leakage guard).
- `_walk_forward_splits()` — non-overlapping half-year train/val/test
  periods (see [[Walk-Forward Validation]]).
- Orchestrate [[Model Factory]] training, [[Feature Engineering PCA]]
  reduction, [[Performance Metrics]] evaluation, [[Portfolio Management]]
  sizing, and [[Visualization]] plotting.
- Write `data/runs/compare/<timestamp>/` outputs
  (`multi_model_comparison.csv`, `run.log`, `plots/`).

## Key interfaces / contracts

- `_model_features(df)` excludes: `target_class`, `r_OC`, `r_CO`, `r_CC`,
  `trading_date`, `symbol`, `timestamp`, `close_prev`, `open`, `close`,
  `high`, `low`, `volume`.
- Uses `RunContext` / `get_project_root` from [[Run Manager]].

## Dependencies

[[Model Factory]], [[Feature Engineering PCA]], [[Performance Metrics]],
[[Portfolio Management]], [[Visualization]], [[Run Manager]], [[scikit-learn]]

## Known constraints / invariants

- Walk-forward splits must remain temporally ordered and non-overlapping
  (see [[Walk-Forward Validation]]).
- PCA must be fit on train only, per split (no leakage).

## Related decisions

[[Acceptance Gates Decision]]
