# news project simple 2 — Work-order ledger

Established: 2026-06-29
Home: /Users/diegoramirez/Python/News Project/news project simple 2/.gitos

Role briefs: `.gitos/roles/` | Brain: `.gitos/brain/` | Handoff: `.gitos/HANDOFF.md`

---

## Open work-orders (by severity)

> Seeded at inception from the handoff's Initial backlog. The orchestrator
> authors full work-order files (`work-orders/wo_NNN.md`) for each and
> moves them out of this provisional list. Severity per the shared
> calibration (consequence, not certainty).

| NNN | Severity | Title | Primary evidence file:line |
|-----|----------|-------|---------------------------|
| 001 | high | Define a locked hold-out (final WF fold or date cutoff) | src/models/pipeline.py (`_walk_forward_splits`) |
| 002 | high | Set the OOS performance floor for the outcome definition (operator decision) | .gitos/HANDOFF.md §Outcome |
| 003 | high | Establish a leakage-free baseline run to activate the no-regression gate | tests/test_data_leakage.py |
| 004 | high | Reconcile Model Factory imports vs README "5 models" claim (ExtraTrees/AdaBoost/MLP/DecisionTree/torch GRU) | src/models/model_factory.py:15-40 |
| 005 | high | Reconcile LightGBM/CatBoost in pyproject `[models]` extra vs README "removed" claim | pyproject.toml:63-67 |
| 006 | medium | Switch primary metric from raw accuracy to weighted F1 + Sharpe | src/models/performance_metrics.py |
| 007 | medium | Implement purged walk-forward splits (5-day buffer) | src/models/pipeline.py (`_walk_forward_splits`) |
| 008 | medium | Apply more aggressive PCA + stronger regularization to combat overfitting | src/models/feature_engineering.py:20-29 |
| 009 | medium | Harden Data Validation with temporal-consistency + calendar edge-case checks | src/features/data_validation.py |
| 010 | medium | Reconcile max-position 25% (README) vs 30% (PaleologoConfig default) | src/models/portfolio_management.py:35 |
| 011 | low | Docs reconciliation: PCA docs + DEAD_CODE.md reference removed files | docs/PCA_SUMMARY.md, docs/DEAD_CODE.md |
| 012 | low | Investigate cluster sentiment "placeholder" features (all zeros) — possible dead code | src/features/sentiment_analysis.py |

---

## Resolved

| NNN | Title | Fix landed in | Notes |
|-----|-------|---------------|-------|

---

## Findings DISPROVED during diagnostic

| NNN | Title | Disproved by | Notes |
|-----|-------|--------------|-------|

---

## Operator next-steps recommendation

<!-- The orchestrator updates this section at checkpoints with the prioritized next action
     and any blocking decisions that need the operator's input. -->

**Inception -> orchestrator handoff (2026-06-29):**

1. **Run `python .gitos/tools/brain_lint.py .gitos/brain`** and do a prune pass on the 10 auto-generated concept pages (flagged `<!-- generated: needs prune pass -->`).
2. **Author full work-order files** for WO-001..012 above (the provisional list came from the handoff backlog seed).
3. **Two operator decisions block progress** on the outcome definition:
   - WO-001: choose the hold-out form (final WF fold vs date cutoff).
   - WO-002: set the OOS performance floor (realistic refs: 3-class acc 45-55%, F1 0.3-0.5, Sharpe 0.5-1.5).
4. **Recommended first dispatch:** WO-004 (Model Factory reconciliation) — it's the highest-severity structural drift and unblocks the keep-it-simple discipline; it's also self-contained and safe to verify.
