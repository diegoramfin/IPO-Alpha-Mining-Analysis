---
tags: [module, features, sentiment]
entity_type: module
maps_to: [src/features/sentiment_analysis.py]
sources: [[README]], [[FinBERT Deployment Strategy]]
created: 2026-06-29
updated: 2026-06-29
---

# Sentiment Analysis

The MODULE that builds sentiment features from overnight news headlines.
The cross-cutting pattern (lexicon + FinBERT combination) is documented
separately as [[Hybrid Sentiment Analysis]]; this page is about the code
entity only.

## Responsibilities

- Produce sentiment features (e.g. `sentiment_ratio`, `sentiment_net`)
  from overnight news headlines via the [[Hybrid Sentiment Analysis]]
  pattern.
- Lexicon path always available; FinBERT path optional (requires
  torch/transformers extra).

## Key interfaces / contracts

- Outputs feed [[Data Pipeline]] interaction features
  (`gap_sentiment_interaction = r_CO * sentiment_ratio`).

## Dependencies

[[nltk]], optional [[FinBERT]] (torch/transformers)

## Known constraints / invariants

- **WO-012 resolved (2026-06-29):** the cluster sentiment placeholder
  features (`cluster_sentiment_mean`, `cluster_sentiment_std`,
  `cluster_is_bullish`, `cluster_is_bearish`) were confirmed permanently
  zero — the two-stage design (placeholder -> fill with returns) was
  never implemented; no later aggregation step exists. The call to
  `build_cluster_sentiment(returns=None)` was removed from
  `build_all_advanced_features`. The `build_cluster_sentiment` function
  itself was preserved for potential future use. This removes 4 zero
  columns from the feature matrix.

## Related decisions

[[Keep It Simple Decision]]
