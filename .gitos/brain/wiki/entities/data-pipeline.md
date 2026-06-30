---
tags: [module, features, data, core]
entity_type: module
maps_to: [src/features/data_pipeline.py]
sources: [[README]], [[Data Leakage Analysis Report]]
created: 2026-06-29
updated: 2026-06-29
---

# Data Pipeline

The dataset-building entry point. Ingests raw prices + news, aligns news to
trading days, filters to the overnight window, engineers the target
variables, and assembles the feature matrix handed to the ML pipeline. Run
via `python -m src.features.data_pipeline`.

## Responsibilities

- Build per-symbol trading calendars and align news to trading days.
- Filter news to the overnight window (`prev_close < timestamp < market_open`).
- Construct target variables `r_CO`, `r_OC`, `r_CC` and the 3-class
  `target_class` (see [[Target Variable Construction]]).
- Orchestrate the feature builders: [[Market Features]], [[Text Features]],
  [[Basic Text Features]], [[Deal Features]], [[Sentiment Analysis]].
- Emit the processed dataset consumed by [[ML Pipeline]].

## Key interfaces / contracts

- `_create_direction_bins(r_OC)`: <-2% -> 0, >+2% -> 2, else 1.
- `_filter_overnight_window()`: enforces `prev_close < timestamp <
  market_open` with an `assert` guarding against post-open news (leakage
  guard).
- Target construction at `data_pipeline.py:403-407` (see
  [[Target Variable Construction]]).
- Interaction features at `data_pipeline.py:436-449`
  (`gap_sentiment_interaction`, `vol_news_interaction`).

## Dependencies

[[Market Features]], [[Text Features]], [[Basic Text Features]],
[[Deal Features]], [[Sentiment Analysis]], [[IO Utils]], [[Market Time Utils]]

## Known constraints / invariants

- All features must use only information available at market open
  (see [[Temporal Feature Shifting]], [[Overnight News Window]]).
- The `assert` in `_filter_overnight_window` is a hard leakage guard —
  do not weaken it.

## Related decisions

[[Acceptance Gates Decision]]
