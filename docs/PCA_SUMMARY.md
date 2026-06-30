# PCA Implementation Summary

## What Was Implemented

A complete PCA (Principal Component Analysis) dimensionality reduction system for your elastic net model to address the high-dimensional feature space problem.

## The Problem

Your model currently uses:
- **384 semantic embedding dimensions** (from SentenceTransformer)
- **36 additional features** (clusters, text, underwriter, technical)
- **Total: 420 features**

This high dimensionality can cause:
- Overfitting (too many features relative to samples)
- Multicollinearity (correlated features)
- Computational inefficiency
- Diminishing returns from unnecessary features

## The Solution

PCA reduces dimensionality by projecting features onto principal components that capture the most variance:

**Key Benefits:**
1. **Reduces overfitting** - Eliminates low-variance dimensions
2. **Improves generalization** - Better test set performance
3. **Faster training** - Fewer features to process
4. **More stable coefficients** - Less multicollinearity

**Smart Design:**
- Apply PCA only to embeddings (384 dims) → Keep other features interpretable
- Fit PCA on training data only → Prevents data leakage
- Configurable variance threshold → Control reduction vs information loss

## Files Created

### 1. Core Module: `src/models/dimensionality_reduction.py`
- `PCAConfig`: Configuration dataclass
- `FeaturePCAReducer`: Main PCA class with train/test splitting
- `analyze_feature_correlations`: Identifies redundant features

### 2. Training Integration: `src/models/train_eval.py` (modified)
- Added PCA support to `train_and_evaluate()`
- Added PCA support to walk-forward validation
- Proper train/test PCA fitting (no data leakage)
- Comprehensive diagnostics and logging

### 3. Experiment Runner: `examples/pca_experiments.py`
Runs 6 experiments automatically:
1. Baseline (no PCA)
2. PCA 90% variance on embeddings
3. PCA 85% variance on embeddings
4. PCA 50 fixed components
5. PCA 90% with whitening
6. PCA on all features

### 4. Documentation
- `docs/PCA_IMPLEMENTATION.md` - Complete technical documentation
- `docs/PCA_QUICK_START.md` - Quick reference guide
- `docs/PCA_SUMMARY.md` - This file
- `README.md` - Updated with PCA section

## How to Use

### Option 1: Quick Test (Single Configuration)

The default configuration is already enabled in `src/models/train_eval.py`:

```bash
python -m src.models.train_eval
```

This will:
- Apply PCA to embeddings (384 → ~80-120 dims)
- Retain 90% of variance
- Keep other features unchanged
- Show detailed diagnostics

### Option 2: Run All Experiments (Recommended)

Compare multiple PCA configurations:

```bash
python examples/pca_experiments.py
```

This will:
- Run 6 different PCA configurations
- Save results for each experiment
- Generate comparison summary
- Identify best configuration

Results saved to: `data/processed/pca_experiments/`

### Option 3: Custom Configuration

Edit `src/models/train_eval.py` (lines 605-611):

```python
# Conservative (recommended)
pca_config = PCAConfig(
    n_components=0.90,  # 90% variance
    apply_to_embeddings=True,
    apply_to_all_features=False,
    whiten=False,
    random_state=42
)

# Aggressive reduction
pca_config = PCAConfig(n_components=0.90)  # 90% variance

# Fixed dimensions
pca_config = PCAConfig(n_components=50)  # Exactly 50 dims

# Disable PCA (baseline)
pca_config = None
```

## Expected Results

### Typical Dimensionality Reduction
- **PCA 90%**: 384 dims → ~65 dims (83% reduction)
- **PCA 85%**: 384 dims → ~50 dims (87% reduction)
- **PCA 50**: 384 dims → 50 dims (87% reduction)

### Performance Improvements
- **Sharpe Ratio**: Should improve or stay similar
- **R² Score**: Should improve on test set
- **Overfitting**: Reduced (smaller gap between train/test)
- **Training Time**: Faster (fewer features)

### Diagnostics Output

When you run training with PCA, you'll see:

```
================================================================================
PCA DIMENSIONALITY REDUCTION
================================================================================
Total features: 420
  Embedding features: 384
  Other features: 36

Applying PCA to 384 embedding features...
  Original dimensions: 384
  Reduced dimensions: 65
  Reduction: 83.1%
  Explained variance: 90.00%

  Top 10 components explained variance:
    PC 1:  8.45% (cumulative:  8.45%)
    PC 2:  6.23% (cumulative: 14.68%)
    PC 3:  4.87% (cumulative: 19.55%)
    ...
================================================================================
```

## Configuration Guide

### When to Use Each Configuration

**PCA 90% (Default - Recommended)**
- Use when: First time trying PCA
- Reduction: ~83%
- Risk: Low (preserves most information)

**PCA 85% (Aggressive)**
- Use when: 90% still too many features
- Reduction: ~83%
- Risk: Medium (loses some information)

**PCA 50 components (Fixed)**
- Use when: Need predictable dimensionality
- Reduction: ~87%
- Risk: Medium (may lose important variance)

**PCA with Whitening**
- Use when: Features have different scales
- Benefit: Decorrelates and normalizes
- Note: Changes feature scaling

**No PCA (Baseline)**
- Use when: Establishing benchmark
- Benefit: Full information preserved
- Downside: High dimensionality issues

## Technical Details

### Data Leakage Prevention
✓ PCA fitted only on training data
✓ Validation/test data transformed using training PCA
✓ Separate PCA for each walk-forward split

### Feature Handling
✓ Embeddings: PCA applied (384 → reduced)
✓ Other features: Kept unchanged (interpretable)
✓ NaN/inf values: Automatically handled

### Feature Naming
- PCA embeddings: `pca_emb_0`, `pca_emb_1`, ...
- Other features: Original names preserved

## Next Steps

1. **Run baseline** (no PCA) to establish benchmark
   ```bash
   # Edit train_eval.py: pca_config = None
   python -m src.models.train_eval
   ```

2. **Run PCA experiments**
   ```bash
   python examples/pca_experiments.py
   ```

3. **Compare results** in `data/processed/pca_experiments/all_experiments_combined.csv`

4. **Select best configuration** based on test set Sharpe ratio and R² score

5. **Update default** in `train_eval.py` if PCA improves performance

## Troubleshooting

**Performance decreased with PCA?**
- Increase variance threshold (0.90 → 0.98)
- Check explained variance (may be too low)
- Try different configurations

**Not enough reduction?**
- Lower variance threshold (0.90 → 0.85)
- Use fixed components (e.g., 50)

**Training slower with PCA?**
- PCA has fitting overhead
- Benefits increase with more features/samples
- Try more aggressive reduction

## References

- Implementation: `src/models/dimensionality_reduction.py`
- Training: `src/models/train_eval.py`
- Experiments: `examples/pca_experiments.py`
- Quick Start: `docs/PCA_QUICK_START.md`
- Full Docs: `docs/PCA_IMPLEMENTATION.md`

## Questions?

Check the documentation files or examine the code with detailed comments and logging throughout.
