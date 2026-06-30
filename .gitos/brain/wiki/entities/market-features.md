---
tags: [module, features]
entity_type: module
maps_to: [src/features/market_features.py]
sources: [[Data Leakage Analysis Report]]
created: 2026-06-29
updated: 2026-06-29
---

# Market Features

Technical-indicator feature builder. Computes volatility, momentum,
high/low, volume, and gap features from price data, all shifted by one day
to prevent look-ahead.

## Responsibilities

- `build_technical_features()` with `TechnicalConfig` (rolling windows:
  vol (5,10,20), momentum (5,10,20), highlow (20,60,252), volume (5,20)).
- Guarantee every rolling feature is `.shift(1)` so only t-1 data is used.

## Key interfaces / contracts

- Consumed by [[Data Pipeline]]. Outputs columns like `vol20_cc`,
  momentum, high/low ranks, volume features.

## Dependencies

[[numpy]], [[pandas]]

## Known constraints / invariants

- The `.shift(1)` on every rolling feature is the core leakage guard for
  technical features (see [[Temporal Feature Shifting]]). Any new rolling
  feature MUST follow this convention.

## Related decisions

[[Acceptance Gates Decision]]
