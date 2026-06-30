---
tags: [overfitting, diagnostic, performance]
source_type: note
sources: [high_accuracy_investigation.md]
created: 2026-06-29
updated: 2026-06-29
---

# High Accuracy Investigation Report

## Summary

A prior diagnostic note investigating suspiciously high model accuracy.
**Critical finding:** the high accuracy is likely overfitting from too many
features, NOT data leakage. Leakage controls are excellent; the
feature-to-sample ratio is dangerously high.

## Key facts

- **Leakage assessment: CLEAN.** `r_CO`<->`r_OC` correlation 0.0455 (very
  low); cluster sentiment features all zeros (placeholders); target
  construction correct; temporal controls excellent; no feature with >0.8
  correlation to target.
- **Overfitting evidence:** 730 features for only 1,025 samples — ratio
  1:1.4 (should be >=1:10, ideally 1:20+). Models can memorize.
- **Class imbalance:** {0: 560, 1: 203, 2: 262} — Class 1 (Neutral) only
  19.8%; accuracy is misleading with imbalance.
- **Feature explosion source:** `build_all_advanced_features` with
  `include_tfidf=True, include_embeddings=True, include_clustering=True,
  include_prototypes=True, include_temporal_novelty=True`.
- **Dataset:** ~3 years (2021-2024), small.
- **Recommendations:** aggressive PCA (n_components=50, variance_threshold=0.90);
  strong regularization (max_depth=3, min_samples_leaf=20, alpha=1.0);
  stop using raw accuracy — use weighted F1, balanced accuracy, per-class
  precision/recall, Sharpe of strategy returns; add purged walk-forward
  (5-day buffer between splits).
- **Realistic expectations:** 3-class accuracy 45-55%, F1 0.3-0.5, Sharpe
  0.5-1.5. **>70% accuracy signals overfitting.**

## Entities mentioned

[[Data Pipeline]], [[Feature Engineering PCA]], [[Model Factory]],
[[Performance Metrics]]

## Concepts covered

[[Overfitting Risk]], [[Walk-Forward Validation]], [[Class Imbalance]],
[[Target Variable Construction]]

## Open questions / action items

- Verify current reported accuracy against the >70% overfitting threshold.
- Implement purged walk-forward splits (file WO).
- Switch primary metric from accuracy to weighted F1 + Sharpe (file WO).
- Reconcile: note says cluster sentiment features are "all zeros
  (placeholders)" — confirm whether clustering is dead code that should be
  removed per the keep-it-simple discipline.
