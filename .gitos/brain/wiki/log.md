# news project simple 2 — brain op log

Established: 2026-06-29

Append one line per operation. Never delete entries — this is the audit trail of how
the brain came to hold what it holds. If an entry is superseded, note it inline on a
new line (do not edit the old line).

---

## Op vocabulary

| Op | Meaning |
|----|---------|
| `ingest` | A document was read and its facts extracted into one or more pages |
| `page-add` | A new wiki page was created |
| `page-update` | An existing wiki page was updated (content or frontmatter) |
| `decision-record` | A new decision page was added (ADR) |
| `merge` | Two near-duplicate pages were merged into one canonical page |
| `reconcile` | A checkpoint reconcile pass ran (reflect → capture → merge → refresh index) |
| `lint` | `brain_lint.py` was run; findings noted |

---

## Log

2026-06-29 | ingest | brain initialized by inception agent — empty skeleton created
2026-06-29 | ingest | handoff ingested → sources/inception-handoff.md (first source, birth record)
2026-06-29 | ingest | README.md → sources/readme.md; flagged 5-models vs imports discrepancy
2026-06-29 | ingest | data_leakage_analysis.md → sources/data-leakage-analysis.md
2026-06-29 | ingest | high_accuracy_investigation.md → sources/high-accuracy-investigation.md
2026-06-29 | ingest | docs/PCA_* → sources/pca-docs.md (STALE file refs noted)
2026-06-29 | ingest | docs/FINBERT_DEPLOYMENT_STRATEGY.md → sources/docs-finbert-strategy.md
2026-06-29 | ingest | docs/DEAD_CODE.md → sources/docs-dead-code.md (STALE pipeline refs)
2026-06-29 | page-add | 17 entity pages (modules + key deps) via aggressive crawl
2026-06-29 | page-add | 10 concept pages (patterns/invariants/domain) — flagged needs-prune-pass
2026-06-29 | decision-record | Acceptance Gates Decision (leakage gate + no-regression)
2026-06-29 | decision-record | Keep It Simple Decision (all 4 predecessor lessons)
2026-06-29 | decision-record | Research-only — no production-handoff contract
2026-06-29 | reconcile | inception seed complete — index + brainmeta refreshed; recommend brain_lint + prune pass
2026-06-29 | decision-record | Hold-out and floor decisions (final WF fold; OOS floor deferred)
2026-06-29 | decision-record | Max position 30 percent (code correct, README stale)
2026-06-29 | page-update | Model Factory entity — WO-004 resolved (dead code removed, IsotonicRegression fixed)
2026-06-29 | page-update | Sentiment Analysis entity — WO-012 resolved (cluster sentiment placeholders removed)
2026-06-29 | page-update | Portfolio Management entity — max-position 30% decision recorded
2026-06-29 | reconcile | Wave 1 complete: WO-004, WO-005, WO-012 resolved; 2 new WOs opened (013 venv, 014 flake8 hygiene)
2026-06-29 | verify | quant-dev + quant-analyst verifiers dispatched; found 5 critical + 6 high + 7 medium issues
2026-06-29 | page-update | Deal Features entity — WO-015 resolved (10 rolling .shift(1) fixes)
2026-06-29 | page-update | Portfolio Management entity — WO-017 resolved (volatility .shift(1) fix)
2026-06-29 | page-update | Performance Metrics entity — WO-018 resolved (3-class CM + Sharpe fallback)
2026-06-29 | reconcile | Wave 2 batch 1 complete: WO-015, WO-017, WO-018, WO-019 resolved; 2 follow-ups (021, 022)
2026-06-29 | decision-record | Feature leakage fix: remove TF-IDF/K-Means/temporal novelty (operator decision)
2026-06-30 | page-update | Walk-Forward Validation concept — WO-001 resolved (hold-out + purge gaps)
2026-06-30 | page-update | Performance Metrics entity — WO-018 + WO-021 resolved (3-class CM)
2026-06-30 | reconcile | Wave 3 complete: WO-001, WO-020, WO-021, WO-022, WO-023 resolved
2026-06-30 | page-update | Data Pipeline entity — WO-025 resolved (reconstructed missing functions)
2026-06-30 | page-update | Deal Features entity — WO-027 resolved (intraday_gap target leakage removed)
2026-06-30 | milestone | WO-003 LEAKAGE-FREE BASELINE ESTABLISHED: GradientBoosting Sharpe 0.66, Acc 74.5%, F1 0.733. Tree model accuracy dropped from 99.5% to 68-75% after removing intraday_gap target leakage. This is the real predictive power.
2026-06-30 | reconcile | Wave 5 complete: WO-006, WO-008, WO-009, WO-014, WO-024 resolved. 35 tests pass.
2026-06-30 | reconcile | Wave 6 complete: WO-011, WO-028 resolved. All docs updated, all tests pass.
2026-06-30 | milestone | ALL WORK-ORDERS RESOLVED. 28 WOs completed across 6 waves. Full test suite: 35 passed, 0 failed. Pipeline runs end-to-end with leakage-free dataset.
2026-06-30 | page-update | Market Features entity — WO-029 resolved (shifted all same-day price features)
2026-06-30 | page-update | Portfolio Management entity — WO-030 resolved (volatility fallback fix)
2026-06-30 | milestone | TRUE LEAKAGE-FREE BASELINE: HistGradientBoosting Sharpe 0.27, Acc 56.7%, F1 0.539. Previous "baseline" (Sharpe 0.66) still had market feature leakage (tech_pct_from_high corr 0.668, tech_close_position corr 0.594). After shifting all same-day price features, correlations dropped to 0.267 and 0.132 respectively. True performance is Sharpe ~0.25, Acc ~50-57%.
