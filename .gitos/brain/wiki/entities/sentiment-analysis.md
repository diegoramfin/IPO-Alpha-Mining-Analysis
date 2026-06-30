---
tags: [module, features, sentiment]
entity_type: module
maps_to: [src/features/sentiment_analysis.py]
sources: [[README]], [[FinBERT Deployment Strategy]]
created: 2026-06-29
updated: 2026-06-29
---

# Sentiment Analysis

Hybrid sentiment feature builder combining lexicon-based and FinBERT
approaches (see [[Hybrid Sentiment Analysis]]).

## Responsibilities

- Produce sentiment features (e.g. `sentiment_ratio`, `sentiment_net`)
  from overnight news headlines.
- Lexicon path always available; FinBERT path optional (requires
  torch/transformers extra).

## Key interfaces / contracts

- Outputs feed [[Data Pipeline]] interaction features
  (`gap_sentiment_interaction = r_CO * sentiment_ratio`).

## Dependencies

[[nltk]], optional [[FinBERT]] (torch/transformers)

## Known constraints / invariants

- [[High Accuracy Investigation Report]] notes "cluster sentiment features
  are all zeros (placeholders)" — possible dead/placeholder code to
  reconcile with the keep-it-simple discipline.

## Related decisions

[[Keep It Simple Decision]]
