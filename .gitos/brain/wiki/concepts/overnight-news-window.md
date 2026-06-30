---
tags: [concept, leakage, domain]
concept_type: invariant
sources: [[Data Leakage Analysis Report]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Overnight News Window

The rule that only news published between the previous close and the next
market open may be used as a feature for that day's intraday prediction.

## How it works in this repo

- [[Data Pipeline]] `_filter_overnight_window()` enforces
  `prev_close < timestamp < market_open`, with an `assert` that no news is
  after market open (a hard leakage guard).
- Session bounds come from [[Market Time Utils]] (`session_bounds_for_trading_day`).
- This is what makes same-day intraday prediction valid: the model sees
  only pre-open information.

## Entities that implement or rely on this concept

[[Data Pipeline]], [[Market Time Utils]], [[Sentiment Analysis]]

## Known exceptions / deviations

- [[Data Leakage Analysis Report]] flags missing calendar edge-case
  handling (holidays, early closes) in [[Data Validation]] — a risk to
  this invariant.

## Related decisions

[[Acceptance Gates Decision]]
