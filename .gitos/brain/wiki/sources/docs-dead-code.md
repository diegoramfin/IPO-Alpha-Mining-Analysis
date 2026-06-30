---
tags: [docs, convention, stale]
source_type: design-doc
sources: [docs/DEAD_CODE.md]
created: 2026-06-29
updated: 2026-06-29
---

# Dead Code Detection Guidelines

## Summary

A conventions doc defining dead code (unused functions, variables, imports)
and the pipeline-awareness rule: code called by the run scripts is NOT dead
even if it looks unused in isolation.

## Key facts

- **Dead code categories:** unused functions, unused variables, unused
  imports.
- **Pipeline-awareness rule:** code reachable from the pipeline entry
  scripts is live; only unreachable code is dead.
- **STALE:** the doc lists "two main pipelines: `run_pipeline.sh` and
  `run_compare_models.sh`". Only `run_pipeline.sh` exists today
  (`run_compare_models.sh` was removed in the simplification). The doc
  also predates the current `run_eda_pipeline.sh`.

## Entities mentioned

[[ML Pipeline]], [[Run Manager]]

## Concepts covered

[[Dead Code Discipline]]

## Open questions / action items

- Update doc to reference the single `run_pipeline.sh` (+ `run_eda_pipeline.sh`)
  or archive it. Fold into a docs-reconciliation work-order.
