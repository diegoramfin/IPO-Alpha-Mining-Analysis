---
tags: [concept, leakage, invariant]
concept_type: invariant
sources: [[Data Leakage Analysis Report]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Temporal Feature Shifting

The invariant that every rolling/lookback feature uses only data available
at t-1 (or earlier), enforced by `.shift(1)`.

## How it works in this repo

- [[Market Features]] (`src/features/market_features.py`) shifts every
  rolling feature (volatility, momentum, high/low, volume, gap) by 1 day.
- [[ML Pipeline]] `_model_features()` excludes raw price columns
  (`open`, `close`, `high`, `low`, `volume`, `close_prev`) and all target
  returns from the feature set.
- Interaction features (`gap_sentiment_interaction`, `vol_news_interaction`)
  are safe because both operands are known at market open.

## Entities that implement or rely on this concept

[[Market Features]], [[ML Pipeline]], [[Data Pipeline]]

## Known exceptions / deviations

- None known; this is a hard invariant. Any new rolling feature MUST shift.

## Related decisions

[[Acceptance Gates Decision]]
