# news project simple 2 — Work-order ledger

Established: 2026-06-29
Home: /Users/diegoramirez/Python/News Project/news project simple 2/.gitos

Role briefs: `.gitos/roles/` | Brain: `.gitos/brain/` | Handoff: `.gitos/HANDOFF.md`

---

## Open work-orders (by severity)

| NNN | Severity | Title | Primary evidence file:line |
|-----|----------|-------|---------------------------|
| 001 | high | Lock the final walk-forward fold as the held-out evaluation slice | src/models/pipeline.py (`_walk_forward_splits`) |
| 003 | high | Establish a leakage-free baseline run to activate the no-regression gate | tests/test_data_leakage.py |
| 013 | high | Regenerate .venv (broken shims point to stale project path) | .venv/bin/flake8, .venv/bin/pytest |
| 006 | medium | Switch primary metric from raw accuracy to weighted F1 + Sharpe | src/models/performance_metrics.py |
| 007 | medium | Implement purged walk-forward splits (5-day buffer) | src/models/pipeline.py (`_walk_forward_splits`) |
| 008 | medium | Apply more aggressive PCA + stronger regularization to combat overfitting | src/models/feature_engineering.py:20-29 |
| 009 | medium | Harden Data Validation with temporal-consistency + calendar edge-case checks | src/features/data_validation.py |
| 014 | medium | Flake8 hygiene: pre-existing warnings in model_factory.py (unused imports, long lines) | src/models/model_factory.py |
| 011 | low | Docs reconciliation: PCA docs + DEAD_CODE.md + README (max-position 25%->30%) reference removed/stale files | docs/PCA_SUMMARY.md, docs/DEAD_CODE.md, README.md |

**Deferred (operator decision):**

| NNN | Severity | Title | Notes |
|-----|----------|-------|-------|
| 002 | high | Set the OOS performance floor for the outcome definition | Deferred until WO-003 (leakage-free baseline) lands — see [[Hold-out and floor decisions]] |
| 010 | medium | Reconcile max-position 25% (README) vs 30% (code) | Resolved as decision: 30% is correct, README is stale. Folded into WO-011 (docs fix). See [[Max position 30 percent]] |

---

## Resolved

| NNN | Title | Fix landed in | Notes |
|-----|-------|---------------|-------|
| 004 | Reconcile Model Factory imports vs README "5 models" claim | Wave 1 commit (pending) | Removed dead imports/classes/functions; fixed latent IsotonicRegression missing-import bug |
| 005 | Remove LightGBM/CatBoost from pyproject.toml models extra | Wave 1 commit (pending) | Operator should run `uv lock` to update lockfile |
| 012 | Investigate cluster sentiment placeholder features | Wave 1 commit (pending) | GO: features permanently zero; removed the call (4 zero-columns dropped). Function preserved. |

---

## Findings DISPROVED during diagnostic

| NNN | Title | Disproved by | Notes |
|-----|-------|--------------|-------|

---

## Operator next-steps recommendation

**Wave 1 complete (2026-06-29). Three work-orders resolved: WO-004, WO-005, WO-012.**

**Operator actions needed:**
1. Run `uv lock` to regenerate the lockfile after WO-005 (LightGBM/CatBoost removal).
2. Consider regenerating `.venv` (`uv sync`) — the venv shims point to a stale project path (WO-013).

**Operator decisions recorded:**
- Hold-out = final walk-forward fold (WO-001 unblocked).
- OOS floor = deferred until WO-003 baseline (WO-002 deferred).
- Max position = 30% (WO-010 resolved as decision; README fix folded into WO-011).

**Next wave (Wave 2 — validation framework):**
- WO-001 (lock the final WF fold) + WO-009 (harden data validation) — these establish the validation infrastructure that all subsequent work depends on.
- WO-013 (venv regeneration) should be done by the operator before implementers can run tests reliably.

**Verification in progress:** quant-dev + quant-analyst verifiers being dispatched to poke holes in the Wave 1 landings.
