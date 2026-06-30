---
status: accepted
decided: 2026-06-29
tags: [core, risk]
created: 2026-06-29
updated: 2026-06-29
---

# Decision: Max position size is 30% (match code, fix README)

## Context

WO-010: the README says 25% max position but `PaleologoConfig.max_position_size`
defaults to 0.30 (30%). The operator was asked which is correct.

## Options considered

**Option A: 25% (match README)** — change the code default to 0.25. More
conservative risk management.

**Option B: 30% (match code)** — update the README to say 30%. Less
conservative, preserves current behavior.

## Decision + why

**Option B.** The operator chose 30% — the code default is correct; the
README is stale. This preserves the current pipeline behavior (no code
change needed) and the README gets updated.

## Consequences / what to watch

- WO-010 becomes a README-only fix (update the docs to say 30%, not 25%).
  This is a low-severity docs fix that can be batched with WO-011 (docs
  reconciliation).
- The 30% max position is now the canonical value. Any future change to
  this parameter requires a new decision page.
