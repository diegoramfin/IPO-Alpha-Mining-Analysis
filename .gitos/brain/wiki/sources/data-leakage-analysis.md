---
tags: [leakage, validation, diagnostic]
source_type: note
sources: [data_leakage_analysis.md]
created: 2026-06-29
updated: 2026-06-29
---

# Data Leakage Analysis Report

## Summary

A prior diagnostic note auditing the codebase for data leakage using
quantitative-finance best practices. Overall assessment: GOOD / Grade A —
strong leakage prevention with proper temporal controls and walk-forward
validation. Flags a few data-validation gaps to harden.

## Key facts

- **Walk-forward splits** (`src/models/pipeline.py::_walk_forward_splits`):
  non-overlapping half-year periods (2023H1->2023H2->2024H1, etc.); prevents
  look-ahead bias.
- **Technical features** (`src/features/market_features.py`): all rolling
  features shifted by 1 day (`.shift(1)`) so features use only t-1 data.
  Covers volatility, momentum, high/low, volume, gap.
- **Overnight news filter** (`src/features/data_pipeline.py::_filter_overnight_window`):
  `prev_close < timestamp < market_open`, with an `assert` that no news is
  after market open.
- **Feature exclusion** (`src/models/pipeline.py::_model_features`): excludes
  targets (`target_class`, `r_OC`, `r_CO`, `r_CC`), metadata, and raw price
  data (`open`, `close`, `high`, `low`, `volume`, `close_prev`).
- **Target construction** (`src/features/data_pipeline.py:403-407`):
  `r_CO = log(open/close_prev)` (gap, known at open), `r_OC = log(close/open)`
  (intraday, the target), `r_CC = log(close/close_prev)` (total). All deemed
  appropriate for post-open trading.
- **Interaction features** (`data_pipeline.py:436-449`): `gap_sentiment_interaction`
  and `vol_news_interaction` deemed safe (both inputs known at open).
- **Gaps flagged:** `src/features/data_validation.py` lacks temporal-consistency
  checks, calendar edge-case handling (holidays/early closes), and news
  timestamp precision validation.
- **Recommended tests:** temporal consistency, news overnight window,
  walk-forward split integrity, target variable leakage.

## Entities mentioned

[[ML Pipeline]], [[Market Features]], [[Data Pipeline]], [[Data Validation]]

## Concepts covered

[[Walk-Forward Validation]], [[Temporal Feature Shifting]],
[[Overnight News Window]], [[Target Variable Construction]]

## Open questions / action items

- Harden `data_validation.py` with temporal-consistency + calendar edge-case
  checks (file WO).
- Implement the recommended automated leakage tests (some may already exist
  in `tests/test_data_leakage.py` — reconcile).
