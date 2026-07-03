# news project simple 2 — Handoff (final state)

> Updated 2026-07-02 to reflect the publication-ready state after 35
> work-orders were resolved across 6 waves + a leakage review + a
> cleanup pass. The original birth certificate is preserved below the
> line; the final-state summary below supersedes it where they differ.

Established: 2026-06-29
Root: /Users/diegoramirez/Python/News Project/news project simple 2
Home: .gitos

---

## Final state summary (2026-07-02)

**Work-orders:** 35 completed across 6 waves + leakage review + cleanup
pass. All critical/high/medium leakage fixed. No open work-orders.

**Leakage fixes landed:**
- WO-015: rolling deal-feature aggregations shifted (.shift(1))
- WO-017: position-sizing volatility leakage shifted
- WO-027: intraday_gap target leakage removed (was 0.964 corr with
  target; caused 99.5% accuracy)
- WO-029/030: market feature leakage discovered and fixed — the
  previous "baseline" (Sharpe 0.66) was contaminated

**True leakage-free baseline (HistGradientBoosting):**
- Sharpe Ratio: 0.27
- Accuracy: 56.7%
- F1 Score: 0.539

These values supersede the earlier GradientBoosting Sharpe 0.66 /
Acc 74.5% / F1 0.733 figures, which were measured before market
feature leakage was discovered and fixed.

**Test suite:** 35 passed, 0 failed (`uv run pytest`).

**Codebase:** cleaned for research presentation — dead models removed
(GMM, LightGBM, CatBoost, ExtraTrees, AdaBoost, MLP), single
production pipeline, docs reconciled (README, INDEX, HANDOFF,
.gitignore).

**Publication-readiness pass (2026-07-02):**
- flake8 clean across all source: src/ 0, tests/ 0, eda/ 0 warnings
- Brain lint: 0 orphans, 0 stale pages, 0 broken wikilinks
- Main pipeline (`run_pipeline.sh`): runs end-to-end, reproducible
- EDA pipeline (`run_eda_pipeline.sh`): 6 scripts, 8 visualizations
- setup_uv.sh: removed unused catboost/lightgbm dependencies
- Dead code removed from src/, tests/, eda/

**Deferred:**
- WO-002: Set OOS performance floor. The true baseline (Sharpe 0.27)
  is now available for the operator to set the floor.

---

## Original birth certificate (inception, 2026-06-29)

> The section below is the immutable birth record written by the
> inception agent. It is preserved as-is for audit; the final-state
> summary above is the current truth.

---

## Project identity

**Name:** news project simple 2
**Domain:** Generate tradeable intraday signals from news sentiment ahead of the open, validated leak-free out-of-sample. (3-class intraday return prediction: 0 Strong Down <-2%, 1 Neutral -2..+2%, 2 Strong Up >+2%, from news sentiment + market features.)
**Stage at inception:** Alpha (mid-build) — `Development Status :: 3 - Alpha` in pyproject.toml; an existing pipeline is already in place.
**Primary language / stack:** Python >=3.11, UV-managed, hatchling build; scikit-learn core; optional torch/transformers for FinBERT; numpy/pandas/scipy data stack.
**Repository root:** /Users/diegoramirez/Python/News Project/news project simple 2
**Pipeline home:** /Users/diegoramirez/Python/News Project/news project simple 2/.gitos

---

## Lifecycle stages

- **draft** — an idea or forward work-order in the INDEX, not yet implemented.
- **candidate** — implemented; passes tests + lint + `run_pipeline.sh` end-to-end + the leakage gate (`test_data_leakage.py`).
- **verified** — candidate that has been trust-but-verified (`git diff`/grep/read) and whose Implementer notes have been adjudicated.
- **resolved** — landed; moved to `work-orders/resolved/` with a fix reference in INDEX.
- **DISPROVED** — a diagnostic finding that evidence showed was not a real defect.

**To advance draft -> candidate:** tests + lint + pipeline run + leakage gate all pass.
**To advance candidate -> verified:** orchestrator verification + Implementer-notes adjudication.
**To advance verified -> resolved:** fix reference recorded in INDEX; work-order archived.

---

## Acceptance criteria

General acceptance gate reference: `~/.agents/skills/gitos/references/acceptance-criteria.md`

Project-specific gates for this project (every unit of work must pass ALL):
1. `uv run pytest` passes (no failing tests).
2. `black` and `flake8` are clean (`uv run black --check src/ tests/ eda/`; `uv run flake8 src/`).
3. `./run_pipeline.sh` completes end-to-end without error.
4. **Leakage gate:** `tests/test_data_leakage.py` passes — no look-ahead bias and no train/test contamination verified. This is a hard floor on every change.
5. **No performance regression** — contingent on a leakage-free baseline being established first. Once a trusted, leakage-free baseline run exists, changes must not regress the primary metrics (weighted F1 + Sharpe of strategy returns; raw accuracy is NOT the primary metric due to class imbalance). Until that baseline exists, this gate is dormant.

Note: the primary metric is weighted F1 + Sharpe, NOT raw accuracy (see [[Class Imbalance]], [[Overfitting Risk]]). >70% accuracy is treated as an overfitting signal, not a success.

---

## Hold-out / test discipline

**No locked hold-out exists at inception.** This is recorded as a GAP to address early.

There is no frozen evaluation slice, final walk-forward fold, or date cutoff that is off-limits to development iteration today. Walk-forward validation (`_walk_forward_splits` in `src/models/pipeline.py`) is the temporal discipline in use, but no single fold is specially locked.

**Action required:** the orchestrator should file a work-order to define a locked hold-out (a final walk-forward fold or an explicit date cutoff) before any model is declared "done." Until then, the no-regression acceptance gate (criterion 5) cannot be meaningfully enforced, because there is no untouched slice to measure against.

---

## Outcome definition

A model with **verified leak-free out-of-sample performance above a floor**, reproducible via `./run_pipeline.sh`.

- "Leak-free" is established by the leakage gate (`test_data_leakage.py`) plus the temporal invariants ([[Temporal Feature Shifting]], [[Overnight News Window]], [[Walk-Forward Validation]]).
- "Out-of-sample" means on the locked hold-out (to be defined — see above).
- The **performance floor is TBD** — an operator decision is required to set the concrete number (realistic reference ranges from [[High Accuracy Investigation Report]]: 3-class accuracy 45-55%, weighted F1 0.3-0.5, Sharpe 0.5-1.5).
- "Reproducible via `./run_pipeline.sh`" — the single production entry point must regenerate the result from the dataset.

---

## Parity status

N/A — no ported reference implementation. This is an original pipeline, not a byte-for-byte port of another system.

---

## Initial backlog seed

- [high] Define a locked hold-out (final WF fold or date cutoff) — prerequisite for the no-regression gate and the outcome definition.
- [high] Set the OOS performance floor for the outcome definition (operator decision).
- [high] Establish a leakage-free baseline run to activate the no-regression gate.
- [high] Reconcile [[Model Factory]] imports vs. README "5 models" claim — ExtraTrees/AdaBoost/MLP/DecisionTree still imported; torch GRU import attempted. Either remove dead code or fix the README.
- [high] Reconcile LightGBM/CatBoost in `pyproject.toml` `[models]` extra vs. README "removed" claim.
- [medium] Switch primary metric from raw accuracy to weighted F1 + Sharpe across the pipeline ([[Performance Metrics]], [[ML Pipeline]]).
- [medium] Implement purged walk-forward splits (5-day buffer) per [[High Accuracy Investigation Report]].
- [medium] Apply more aggressive PCA (`n_components=50`, `variance_threshold=0.90`) and stronger regularization to combat [[Overfitting Risk]].
- [medium] Harden [[Data Validation]] with temporal-consistency + calendar edge-case checks per [[Data Leakage Analysis Report]].
- [medium] Reconcile max-position 25% (README) vs 30% (`PaleologoConfig.max_position_size`).
- [low] Docs reconciliation: PCA docs + DEAD_CODE.md reference removed files (`dimensionality_reduction.py`, `train_eval.py`, `examples/`, `run_compare_models.sh`).
- [low] Investigate cluster sentiment "placeholder" features (all zeros per [[High Accuracy Investigation Report]]) — possible dead code.

---

## Predecessor lessons

Honor these front-of-mind on every change (see [[Keep It Simple Decision]]):

1. **Watch for data leakage / look-ahead at every change.** The codebase has strong controls ([[Temporal Feature Shifting]], [[Overnight News Window]], [[Walk-Forward Validation]]) but [[Data Leakage Analysis Report]] flagged validation gaps. Leakage is the project's defining risk.
2. **Distrust implausibly high accuracy — investigate before celebrating.** [[High Accuracy Investigation Report]] found the high accuracy was overfitting (730 features / 1,025 samples), not leakage. >70% accuracy is an overfitting signal.
3. **Keep it simple.** The current state is the product of deliberate simplification (README "What Was Removed": GMM, LightGBM/CatBoost, ExtraTrees/AdaBoost/MLP, dual pipeline, dead code). Resist re-adding complexity; re-introducing removed models/deps requires explicit justification.
4. **Dependency pain drove removals.** LightGBM/CatBoost/torch were problematic. Prefer the lean dependency set; where dependency pain can be solved (e.g. torch platform-conditional pins), pursue the fix rather than working around it.

---

## Production target

**Targeting production?** no — research artifact only.

No production-handoff contract is laid at inception. If the operator later decides to deploy (paper or real capital), re-open [[Research-only no production]] and lay the contract (template: `~/.agents/skills/gitos/references/production-handoff-contract.md`).

---

## Brain seed summary

**Ingest depth chosen at inception:** aggressive

**What was seeded:**
- Handoff (this file) -> `brain/wiki/sources/handoff.md` (first source, the birth record).
- `README.md` -> `sources/readme.md` (flagged 5-models-vs-imports discrepancy).
- `data_leakage_analysis.md` -> `sources/data-leakage-analysis.md`.
- `high_accuracy_investigation.md` -> `sources/high-accuracy-investigation.md`.
- `docs/PCA_*` -> `sources/docs-pca-summary.md` (STALE file references noted).
- `docs/FINBERT_DEPLOYMENT_STRATEGY.md` -> `sources/docs-finbert-strategy.md` (not currently applicable — research-only).
- `docs/DEAD_CODE.md` -> `sources/docs-dead-code.md` (STALE pipeline references).
- 17 entity pages via codebase crawl: 15 modules (`src/features/*`, `src/models/*`, `src/analysis/*`, `src/utils/*`) + key dependencies (scikit-learn, XGBoost, Optuna, torch, FinBERT, nltk, numpy/pandas/scipy).
- 10 concept pages (patterns/invariants/domain), each flagged `<!-- generated: needs prune pass -->`: Walk-Forward Validation, Temporal Feature Shifting, Overnight News Window, Target Variable Construction, Overfitting Risk, Class Imbalance, Hybrid Sentiment Analysis, Paleologo Position Sizing, PCA Dimensionality Reduction, Dead Code Discipline.
- 3 decision pages: Acceptance Gates, Keep It Simple, Research-only.
- `wiki/index.md` + `wiki/log.md` + `.brainmeta.json` refreshed.

**Recommended next step for the orchestrator:** run `python .gitos/tools/brain_lint.py .gitos/brain` and do a prune pass on the auto-generated concept pages.

---

*Inception agent: gitos skill / inception role*
*Schema: `~/.agents/skills/gitos/references/brain-schema.md`*
