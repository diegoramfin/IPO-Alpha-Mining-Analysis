---
tags: [docs, pca, stale]
source_type: design-doc
sources: [docs/PCA_SUMMARY.md, docs/PCA_IMPLEMENTATION.md, docs/PCA_QUICK_START.md]
created: 2026-06-29
updated: 2026-06-29
---

# PCA docs (SUMMARY / IMPLEMENTATION / QUICK_START)

## Summary

Three docs describing a PCA dimensionality-reduction system added to address
the high-dimensional feature space (384 embedding dims + 36 others = 420).
**STALE:** these docs reference a prior code structure that no longer exists.

## Key facts

- **Problem framed:** 384 SentenceTransformer embedding dims + 36 other
  features = 420 total; overfitting + multicollinearity risk.
- **Design:** PCA applied to embeddings only (keep other features
  interpretable); fit on train only (no leakage); configurable variance
  threshold. Default 95% variance -> ~87 dims (77% reduction).
- **STALE FILE REFERENCES:** docs cite `src/models/dimensionality_reduction.py`,
  `src/models/train_eval.py`, and `examples/pca_experiments.py` — NONE of
  these exist in the current tree. The live implementation is
  [[Feature Engineering PCA]] at `src/models/feature_engineering.py`
  (`PCAConfig`, `FeaturePCAReducer`), wired into [[ML Pipeline]]
  (`src/models/pipeline.py`).
- **STALE ENTRY POINT:** docs cite `python -m src.models.train_eval`; the
  live entry point is `./run_pipeline.sh` / `src/models/pipeline.py`.

## Entities mentioned

[[Feature Engineering PCA]], [[ML Pipeline]]

## Concepts covered

[[PCA Dimensionality Reduction]], [[Overfitting Risk]]

## Open questions / action items

- Docs drift: PCA docs reference removed files. File a work-order to either
  update these docs to point at `feature_engineering.py`/`pipeline.py` or
  archive them. (Honor keep-it-simple + no-dead-code discipline.)
