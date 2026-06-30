---
tags: [concept, risk, pattern]
concept_type: pattern
sources: [[README]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Paleologo Position Sizing

Position-sizing heuristics from Paleologo's "Advanced Portfolio Management"
Ch.6, converting predictions into sized positions with risk management.

## How it works in this repo

- [[Portfolio Management]] (`src/models/portfolio_management.py`)
  implements proportional, risk-parity, and mean-variance sizing with
  volatility scaling and confidence filtering.
- Default: `risk_parity`, `max_position_size=0.30`, `target_leverage=1.0`,
  `volatility_lookback=20`, `min_confidence_threshold=0.55`.

## Entities that implement or rely on this concept

[[Portfolio Management]], [[ML Pipeline]], [[Performance Metrics]]

## Known exceptions / deviations

- [[README]] says 25% max position; code default is 30% — reconcile.

## Related decisions

[[Keep It Simple Decision]]
