---
status: accepted
decided: 2026-06-29
tags: [core, validation]
created: 2026-06-29
updated: 2026-06-29
---

# Decision: Lock the final walk-forward fold as the hold-out; defer the OOS floor

## Context

Two operator decisions were blocking the outcome definition: the hold-out
form (WO-001) and the OOS performance floor (WO-002). The operator was
asked during the Wave 1 dispatch session.

## Options considered

**Hold-out form:**
- Option A: Lock the last walk-forward split as the untouched final
  evaluation fold.
- Option B: Lock everything after a specific date cutoff.
- Option C: Both (fold + date cutoff).

**OOS floor:**
- Option A: F1 >= 0.35, Sharpe >= 0.8.
- Option B: F1 >= 0.40, Sharpe >= 1.0.
- Option C: Defer until the leakage-free baseline run (WO-003) establishes
  what's achievable.

## Decision + why

**Hold-out: Option A** — lock the final walk-forward fold. The operator
chose this as the simplest discipline that fits the existing validation
framework. The last WF split (e.g. 2024H1 train -> 2024H2 val -> 2025H1
test) becomes the untouched final evaluation fold, only touched at final
evaluation.

**OOS floor: Option C** — defer until the leakage-free baseline run
(WO-003) establishes what's achievable. Setting a floor before knowing
the leak-free baseline risks setting it too high (unreachable) or too low
(meaningless).

## Consequences / what to watch

- WO-001 is now unblocked: the implementer locks the last WF split and
  marks it as the held-out evaluation fold in the code + docs.
- WO-002 stays deferred until WO-003 (leakage-free baseline) lands. The
  orchestrator should sequence WO-003 before revisiting WO-002.
- The no-regression acceptance gate (criterion 5) can activate once both
  WO-001 and WO-003 are resolved.
