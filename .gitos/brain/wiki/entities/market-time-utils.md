---
tags: [module, utils, time]
entity_type: module
maps_to: [src/utils/market_time.py]
sources: [[Data Pipeline]]
created: 2026-06-29
updated: 2026-06-29
---

# Market Time Utils

Trading-session time helpers.

## Responsibilities

- `ensure_ny_tz`, `session_bounds_for_trading_day` — used by [[Data Pipeline]]
  to compute `prev_close` / `market_open` bounds for the overnight news
  window (see [[Overnight News Window]]).

## Known constraints / invariants

- Correctness here is load-bearing for the leakage guard: bad session
  bounds would let post-open news through.
