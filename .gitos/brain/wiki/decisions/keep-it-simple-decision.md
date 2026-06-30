---
status: accepted
decided: 2026-06-29
tags: [core, inception]
created: 2026-06-29
updated: 2026-06-29
---

# Decision: Honor the keep-it-simple + solve-dependency-pain predecessor lessons

## Context

The repo's current state is the product of a deliberate simplification
([[README]] "What Was Removed": GMM, LightGBM/CatBoost, ExtraTrees/AdaBoost/MLP,
dual pipeline, dead code). The operator named four predecessor lessons to
honor front-of-mind: (1) watch for leakage, (2) distrust implausibly high
accuracy, (3) keep it simple, (4) dependency pain drove removals — solve
dep pain if possible.

## Options considered

**Option A: Honor leakage + high-accuracy lessons only**
- Pro: focused on the quantitative risks.
- Con: ignores the structural drift risk (re-adding complexity, dead code,
  problematic deps) that the simplification was meant to prevent.

**Option B: Honor all four, including keep-it-simple + dependency pain**
- Pro: preserves the structural discipline that produced the current state;
  matches the operator's explicit "all of these, solve dep pain if
  possible."
- Con: requires vigilance against scope creep and dep re-introduction on
  every change.

## Decision + why

**Option B.** The operator explicitly chose all four. The orchestrator
treats re-adding removed models, re-introducing problematic deps, and
accumulating dead code as decisions that need explicit justification, not
defaults. Where dependency pain can be solved (e.g. torch/transformers
platform-conditional pins), pursue the fix rather than working around it.

## Consequences / what to watch

- [[Model Factory]] imports (ExtraTrees/AdaBoost/MLP/DecisionTree, torch
  GRU) vs. README's "5 models" claim must be reconciled — either the
  imports are dead code to remove, or the README is stale.
- LightGBM/CatBoost still listed in the `models` extra despite README
  claiming removal — reconcile.
- Cluster sentiment "placeholder" features ([[Sentiment Analysis]]) may be
  dead code.
- Docs drift ([[PCA docs]], [[Dead Code Detection Guidelines]]) references
  removed files — docs reconciliation work-order.
