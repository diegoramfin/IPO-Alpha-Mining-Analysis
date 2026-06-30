---
tags: [concept, sentiment, pattern]
concept_type: pattern
sources: [[README], [FinBERT Deployment Strategy]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Hybrid Sentiment Analysis

Combining lexicon-based and FinBERT transformer sentiment to produce
sentiment features.

## How it works in this repo

- [[Sentiment Analysis]] (`src/features/sentiment_analysis.py`) produces
  features like `sentiment_ratio`, `sentiment_net`.
- Lexicon path ([[nltk]]) is always available; FinBERT path ([[FinBERT]],
  optional torch/transformers extra) is the advanced half.
- Outputs feed [[Data Pipeline]] interaction features
  (`gap_sentiment_interaction = r_CO * sentiment_ratio`).

## Entities that implement or rely on this concept

[[Sentiment Analysis]], [[FinBERT]], [[Data Pipeline]]

## Known exceptions / deviations

- [[High Accuracy Investigation Report]] notes cluster sentiment features
  are "all zeros (placeholders)" — possible dead/placeholder code.

## Related decisions

[[Keep It Simple Decision]]
