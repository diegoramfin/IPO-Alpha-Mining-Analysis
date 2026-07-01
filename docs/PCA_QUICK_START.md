# PCA Quick Start Guide

## TL;DR - Get Started in 3 Steps

### Step 1: Enable PCA in Training

Edit `src/models/train_eval.py` main function (lines 605-611):

```python
pca_config = PCAConfig(
    n_components=0.90,  # Retain 90% of variance
    apply_to_embeddings=True,
    apply_to_all_features=False,
    whiten=False,
    random_state=42
)
```

### Step 2: Run Training

```bash
python -m src.models.train_eval
```

### Step 3: Check Results

Look for PCA output in logs:
```
PCA DIMENSIONALITY REDUCTION
Total features: 420
  Embedding features: 384
  Other features: 36

Applying PCA to 384 embedding features...
  Original dimensions: 384
  Reduced dimensions: 87
  Reduction: 77.3%
  Explained variance: 90.00%
```

## Common Configurations

### Conservative (Recommended First Try)
```python
PCAConfig(n_components=0.90, apply_to_embeddings=True)
```
- **Reduces**: 384 → ~80-120 dims
- **Keeps**: 90% variance
- **Risk**: Low

### Aggressive (More Reduction)
```python
PCAConfig(n_components=0.90, apply_to_embeddings=True)
```
- **Reduces**: 384 → ~50-80 dims
- **Keeps**: 90% variance
- **Risk**: Medium

### Fixed Dimensions
```python
PCAConfig(n_components=50, apply_to_embeddings=True)
```
- **Reduces**: 384 → exactly 50 dims
- **Keeps**: ~85-90% variance
- **Risk**: Medium

### Disable PCA (Baseline)
```python
pca_config = None
```

## Run All Experiments

Compare multiple PCA configurations automatically:

```bash
python examples/pca_experiments.py
```

This runs 6 experiments and saves comparison to:
`data/processed/pca_experiments/all_experiments_combined.csv`

## What to Expect

### Benefits
- ✓ Reduced overfitting (better test performance)
- ✓ Faster training (fewer features)
- ✓ More stable model (less multicollinearity)
- ✓ Better elastic net performance (curse of dimensionality)

### Metrics to Watch
- **Sharpe Ratio**: Should improve or stay similar
- **R² Score**: Should improve on test set
- **Total Return**: Should improve
- **Training Time**: Should decrease

### Typical Results
- **Baseline (no PCA)**: 384 embedding dims
- **PCA 90%**: ~87 dims (77% reduction)
- **PCA 90%**: ~65 dims (83% reduction)
- **PCA 50 fixed**: 50 dims (87% reduction)

## Troubleshooting

**Q: PCA made performance worse?**
- Try higher variance threshold (0.90 → 0.98)
- Check if too much reduction (increase n_components)

**Q: Not enough reduction?**
- Lower variance threshold (0.90 → 0.85)
- Use fixed components (e.g., 50)

**Q: Want to apply PCA to all features?**
```python
PCAConfig(
    n_components=0.90,
    apply_to_embeddings=False,
    apply_to_all_features=True
)
```

## Next Steps

1. Run baseline (no PCA) to establish benchmark
2. Run PCA with 90% variance
3. Compare results
4. If improved, keep PCA enabled
5. If not, try different configurations

## Full Documentation

See `docs/PCA_IMPLEMENTATION.md` for complete details.
