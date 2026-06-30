---
tags: [core, inception]
source_type: handoff
sources: [.gitos/HANDOFF.md]
created: 2026-06-29
updated: 2026-06-29
---

# Inception handoff (birth certificate)

## Summary

The immutable birth record written once at inception (2026-06-29) by the
inception agent. It fixes the project's identity, acceptance gates, hold-out
discipline, outcome, lifecycle, production target, predecessor lessons, and
brain-seed summary as they were the day the project was brought into the
GitOS pipeline. It is never edited after inception; evolution moves into
brain pages that link back to it.

## Key facts

- **Identity:** Generate tradeable intraday signals from news sentiment ahead
  of the open, validated leak-free out-of-sample. (3-class intraday return
  prediction: 0 Strong Down <-2%, 1 Neutral -2..+2%, 2 Strong Up >+2%.)
- **Stage at inception:** Alpha (`Development Status :: 3 - Alpha` in
  pyproject.toml); mid-build with an existing pipeline.
- **Stack:** Python >=3.11, UV-managed, hatchling build, scikit-learn core,
  optional torch/transformers for FinBERT.
- **Acceptance gate:** `uv run pytest` passes + black/flake8 clean +
  `run_pipeline.sh` completes end-to-end + `test_data_leakage.py` passes
  (no look-ahead / no train-test contamination) + no performance regression
  on a leakage-free baseline.
- **Hold-out discipline:** NONE at inception — recorded as a gap to address.
- **Outcome:** A model with verified leak-free out-of-sample performance
  above a floor (floor TBD), reproducible via `run_pipeline.sh`.
- **Production target:** No — research artifact only; no production-handoff
  contract laid (see [[Research-only no production]]).
- **Predecessor lessons (honor front-of-mind):** (1) watch for data leakage /
  look-ahead at every change; (2) distrust implausibly high accuracy —
  investigate before celebrating; (3) keep it simple — no redundant models,
  single pipeline, no dead code, resist re-adding complexity; (4) dependency
  pain drove removals (LightGBM/CatBoost/torch problematic) — prefer the lean
  dependency set, solve dep pain if possible.
- **Brain ingest depth:** aggressive.

## Entities mentioned

[[Data Pipeline]], [[ML Pipeline]], [[Model Factory]], [[Portfolio Management]],
[[Feature Engineering PCA]], [[Market Features]], [[Sentiment Analysis]],
[[Run Manager]]

## Concepts covered

[[Walk-Forward Validation]], [[Temporal Feature Shifting]],
[[Overnight News Window]], [[Target Variable Construction]],
[[Overfitting Risk]], [[Hybrid Sentiment Analysis]]

## Open questions / action items

- No locked hold-out exists — file a work-order to define one (final WF fold
  or date cutoff) before any model is declared "done".
- The OOS performance floor for the outcome definition is TBD — needs an
  operator decision.
