---
tags: [module, models, risk]
entity_type: module
maps_to: [src/models/portfolio_management.py]
sources: [[README]]
created: 2026-06-29
updated: 2026-06-29
---

# Portfolio Management

Paleologo position-sizing implementation (from Paleologo's "Advanced
Portfolio Management" Ch.6). Converts model predictions into sized
positions with risk management.

## Responsibilities

- `PaleologoPositionSizer` + `PaleologoConfig`: proportional, risk-parity,
  and mean-variance sizing; volatility scaling; confidence filtering.
- `calculate_strategy_returns_with_paleologo()` and
  `create_paleologo_config()`.
- Defaults: `sizing_method="risk_parity"`, `max_position_size=0.30`,
  `target_leverage=1.0`, `volatility_lookback=20`,
  `min_confidence_threshold=0.55`.

## Key interfaces / contracts

- Consumed by [[ML Pipeline]] to produce strategy returns for
  [[Performance Metrics]].

## Dependencies

[[numpy]], [[pandas]]

## Known constraints / invariants

- **DISCREPANCY:** [[README]] says 25% max position; code default is 30%.
  Reconcile (see open WO).

## Related decisions

[[Keep It Simple Decision]]
