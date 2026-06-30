---
status: accepted
decided: 2026-06-29
tags: [core, inception]
created: 2026-06-29
updated: 2026-06-29
---

# Decision: Adopt leakage-gated, no-regression acceptance criteria

## Context

At inception the operator defined what "done" means for a unit of work.
The repo already wires `uv run pytest`, `black`, `flake8`, and
`run_pipeline.sh`, and has `tests/test_data_leakage.py`. Two prior
diagnostic notes ([[Data Leakage Analysis Report]],
[[High Accuracy Investigation Report]]) make leakage and overfitting the
live concerns. There is no locked hold-out yet, and no quantitative
performance floor is set.

## Options considered

**Option A: Tests + lint + pipeline runs only**
- Pro: simplest; matches what's already wired.
- Con: doesn't enforce the project's defining risk (leakage); allows
  performance regressions to land silently.

**Option B: Add a leakage gate**
- Pro: enforces the project's core invariant at every change.
- Con: requires `test_data_leakage.py` to stay meaningful and complete.

**Option C: Add a leakage gate + no-performance-regression, contingent on a
leakage-free baseline**
- Pro: guards both correctness (leakage) and quality (regression) without
  locking a specific floor before the baseline is trusted.
- Con: regression check is only meaningful once the baseline is verified
  leak-free — a prerequisite, not a gate today.

## Decision + why

**Option C.** The operator chose "tests + lint + pipeline runs + leakage
gate + no performance regression, dependent on the base performance being
leakage-free." The leakage gate is the hard floor now; the no-regression
check activates once a leakage-free baseline is established. This directly
honors the predecessor lessons (watch for leakage; distrust implausible
accuracy).

## Consequences / what to watch

- `test_data_leakage.py` must be kept comprehensive — it is now a release
  gate, not a nice-to-have. Hardening [[Data Validation]] is a priority.
- A leakage-free baseline run must be captured before regression checks
  are meaningful — file a work-order.
- No locked hold-out exists yet (see [[Inception handoff]]); defining one
  is a prerequisite for trustworthy regression measurement.
