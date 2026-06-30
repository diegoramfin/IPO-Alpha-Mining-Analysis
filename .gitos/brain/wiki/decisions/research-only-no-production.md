---
status: accepted
decided: 2026-06-29
tags: [core, inception]
created: 2026-06-29
updated: 2026-06-29
---

# Decision: Research-only — no production-handoff contract

## Context

The operator was asked whether the project ships to production/paper
trading or is a research artifact. The outcome definition is a leak-free
OOS model above a floor, reproducible via `run_pipeline.sh`.

## Options considered

**Option A: Research only**
- Pro: no production-handoff contract overhead; focus on methodology and
  leak-free OOS validity.
- Con: foregoes the production-handoff skeleton.

**Option B: Paper-trading / production target**
- Pro: lays the production-handoff contract early.
- Con: premature — the project has no production harness and an
  overfitting problem to solve first.

## Decision + why

**Option A.** The project is a research artifact. No production-handoff
contract is laid at inception. The [[FinBERT Deployment Strategy]] doc's
production-rollout framing is not currently applicable.

## Consequences / what to watch

- If the operator later decides to deploy, re-open this decision and lay
  the production-handoff contract (template:
  `~/.agents/skills/gitos/references/production-handoff-contract.md`).
- Do not invest in production harnessing (feature flags, alerting, etc.)
  until this decision is revisited.
