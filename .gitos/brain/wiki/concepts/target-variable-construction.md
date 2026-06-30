---
tags: [concept, target, domain]
concept_type: domain
sources: [[Data Leakage Analysis Report], [High Accuracy Investigation Report]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Target Variable Construction

How the prediction target (and the related returns) are built from prices.

## How it works in this repo

- [[Data Pipeline]] `data_pipeline.py:403-407`:
  - `r_CO = log(open / close_prev)` — overnight gap return, known at open
    (usable as a feature).
  - `r_OC = log(close / open)` — intraday return, the prediction target.
  - `r_CC = log(close / close_prev)` — total return, for performance eval.
- `_create_direction_bins(r_OC)`: <-2% -> class 0, >+2% -> class 2, else
  class 1. This is the 3-class `target_class`.
- [[High Accuracy Investigation Report]] confirmed `r_CO`<->`r_OC`
  correlation is 0.0455 (very low) — no leakage between the gap feature
  and the intraday target.

## Entities that implement or rely on this concept

[[Data Pipeline]], [[ML Pipeline]], [[Performance Metrics]]

## Known exceptions / deviations

- None; target construction was audited and found correct.

## Related decisions

[[Acceptance Gates Decision]]
