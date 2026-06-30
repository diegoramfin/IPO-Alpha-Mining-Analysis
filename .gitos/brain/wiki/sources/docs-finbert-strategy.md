---
tags: [docs, sentiment, finbert]
source_type: design-doc
sources: [docs/FINBERT_DEPLOYMENT_STRATEGY.md]
created: 2026-06-29
updated: 2026-06-29
---

# FinBERT Deployment Strategy

## Summary

A phased rollout plan for FinBERT sentiment analysis: shadow mode -> A/B
testing -> gradual rollout -> full migration, with monitoring, alerting,
rollback triggers, and caching strategy. Written for a production-deployment
context.

## Key facts

- **4 phases:** Shadow (parallel, no prod impact) -> A/B (10/10/80 traffic
  split) -> Gradual rollout (25/25/50 then 50/25/25) -> Full migration.
- **Success thresholds:** inference latency <100ms/batch, memory increase
  <500MB, >=5% metric improvement, error rate <1%.
- **Rollback triggers:** >10% latency increase, >15% sentiment-agreement
  drop, >5% error-rate increase, >2GB memory increase.
- **Fallback:** graceful degradation to lexicon; circuit breaker; model
  caching; feature isolation.
- **Config references:** `config/feature_flags.py`, `config/performance.py`
  — neither exists in the current tree (no `config/` package). This doc
  assumes a production harness that the project does not currently have
  (research-only per [[Inception handoff]]).

## Entities mentioned

[[Sentiment Analysis]], [[FinBERT]]

## Concepts covered

[[Hybrid Sentiment Analysis]]

## Open questions / action items

- This doc assumes a production deployment the project is NOT targeting
  (research-only). Reconcile: archive, or keep as a forward-looking
  reference clearly marked as not-currently-applicable.
