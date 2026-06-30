---
tags: [concept, convention]
concept_type: convention
sources: [[Dead Code Detection Guidelines]]
created: 2026-06-29
updated: 2026-06-29
---

<!-- generated: needs prune pass -->

# Dead Code Discipline

The convention that unreachable code (unused functions, variables,
imports) is removed, with a pipeline-awareness carve-out.

## How it works in this repo

- [[Dead Code Detection Guidelines]]: code reachable from the pipeline
  entry scripts (`run_pipeline.sh`, `run_eda_pipeline.sh`) is live even
  if it looks unused in isolation.
- Reinforced by [[README]] "What Was Removed" simplification log and the
  keep-it-simple predecessor lesson.

## Entities that implement or rely on this concept

[[ML Pipeline]], [[Run Manager]]

## Known exceptions / deviations

- [[Model Factory]] still imports ExtraTrees/AdaBoost/MLP/DecisionTree
  and attempts a torch GRU import despite README claiming removal —
  possible dead code to reconcile.
- Cluster sentiment features reported as all-zeros placeholders
  ([[Sentiment Analysis]]) — possible dead code.

## Related decisions

[[Keep It Simple Decision]]
