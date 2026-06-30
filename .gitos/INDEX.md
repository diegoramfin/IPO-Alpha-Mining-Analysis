# news project simple 2 — Work-order ledger

Established: 2026-06-29
Home: /Users/diegoramirez/Python/News Project/news project simple 2/.gitos

Role briefs: `.gitos/roles/` | Brain: `.gitos/brain/` | Handoff: `.gitos/HANDOFF.md`

---

## Open work-orders (by severity)

| NNN | Severity | Title | Primary evidence file:line |
|-----|----------|-------|---------------------------|
| (none) | | All work-orders resolved | |

**Deferred (operator decision):**

| NNN | Severity | Title | Notes |
|-----|----------|-------|-------|
| 002 | high | Set the OOS performance floor for the outcome definition | Deferred until WO-003 (leakage-free baseline) lands — see [[Hold-out and floor decisions]]. Baseline now available: GradientBoosting Sharpe 0.66, Acc 74.5% |
| 010 | medium | Reconcile max-position 25% (README) vs 30% (code) | Resolved as decision: 30% is correct, README is stale. Folded into WO-011 (docs fix). See [[Max position 30 percent]] |

---

## Resolved

| NNN | Title | Fix landed in | Notes |
|-----|-------|---------------|-------|
| 004 | Reconcile Model Factory imports vs README "5 models" claim | Wave 1 commit | Removed dead imports/classes/functions; fixed latent IsotonicRegression missing-import bug |
| 005 | Remove LightGBM/CatBoost from pyproject.toml models extra | Wave 1 commit | Operator should run `uv lock` to update lockfile |
| 012 | Investigate cluster sentiment placeholder features | Wave 1 commit | GO: features permanently zero; removed the call (4 zero-columns dropped). Function preserved. |
| 015 | Fix data leakage in deal_features.py rolling features | Wave 2 batch 1 commit | Added .shift(1) to 10 rolling aggregations (quantiles, correlations, std, Hurst) |
| 017 | Fix position sizing volatility leakage | Wave 2 batch 1 commit | Added .shift(1) to rolling std in _calculate_volatilities |
| 018 | Fix 3-class confusion matrix + Sharpe annualization | Wave 2 batch 1 commit | Replaced binary CM with 3-class; removed sqrt(250) fallback. Follow-up: WO-021 |
| 016 | Remove leakage-prone features (TF-IDF, K-Means, temporal novelty) | Wave 2 batch 2 commit | Operator decision: remove. Disabled at call site + added warnings. ~500->~400 features |
| 001 | Lock final WF fold as hold-out + add purge gaps | Wave 3 commit | 2 WF splits (was 3) with 7-day purge gaps. New _hold_out_split() for final eval |
| 021 | Adapt model_evaluation.py to 3-class confusion matrix | Wave 3 commit | Replaced binary TP/TN/FP/FN display with 3x3 matrix. Updated to _weighted keys |
| 022 | Fix test calling nonexistent create_paleologo_sizer | Wave 3 commit | Replaced with create_paleologo_config + PaleologoPositionSizer. Follow-up: WO-023 |
| 020 | Remove dead AdaBoost debug code from pipeline.py | Wave 3 cleanup commit | Dead code from WO-004 AdaBoost removal |
| 023 | Fix target_daily_exposure -> target_leverage in test_position_sizing.py | Wave 3 cleanup commit | 4 refs fixed. Follow-up: WO-024 (3 src-side API bugs) |
| 025 | Reconstruct missing build_structured_text_features + extract_offering_price | Wave 4 commit | Data pipeline was broken since initial commit. Added 6 binary text indicators + price extraction |
| 026 | Fix max_position_size from 25% to 30% | Wave 4 commit | Operator decision. Pipeline line 921 was stale |
| 027 | Remove intraday_gap target leakage from deal_features.py | Wave 4 commit | CRITICAL: intraday_gap = (close-open)/open = target r_OC. 0.964 corr. Caused 99.5% accuracy |
| 003 | Establish leakage-free baseline | Wave 4 run | GradientBoosting: Sharpe 0.66, Acc 74.5%, F1 0.733. Realistic results without target leakage |
| 006 | Switch primary displayed metric from accuracy to weighted F1 + Sharpe | Wave 5 commit | Display reordered: Sharpe > F1 > Acc |
| 008 | Apply more aggressive PCA + stronger regularization | Wave 5 commit | PCA default 0.95->0.90. Also fixed pipeline.py override |
| 009 | Harden Data Validation with temporal-consistency + calendar checks | Wave 5 commit | Added 4 new validation functions |
| 014 | Flake8 hygiene in model_factory.py | Wave 5 commit | 11 warnings fixed (unused imports, long lines, etc.) |
| 024 | Fix API mismatches in portfolio_management.py | Wave 5 commit | Fixed 7 test failures. Real bug: _normalize_portfolio was global not per-date |
| 011 | Docs reconciliation: PCA + DEAD_CODE + README | Wave 6 commit | Updated all 3 docs with Waves 1-5 changes |
| 028 | Fix 4 pre-existing test failures in test_data_leakage.py | Wave 6 commit | Tests expected non-existent columns. All 9 leakage tests now pass |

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
