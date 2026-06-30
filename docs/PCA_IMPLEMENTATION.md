# PCA Dimensionality Reduction Implementation

## Overview

This document describes the PCA (Principal Component Analysis) implementation for reducing feature dimensionality in the elastic net model pipeline. The goal is to improve model performance by reducing the curse of dimensionality while retaining most of the variance in the data.

## Problem Statement

The current model uses **384 semantic embedding dimensions** plus additional features (clusters, text, underwriter, technical), resulting in a high-dimensional feature space. This can lead to:

- **Overfitting**: Too many features relative to samples
- **Computational inefficiency**: Slower training and inference
- **Multicollinearity**: Correlated features reducing model stability
- **Diminishing returns**: Many features may contribute little predictive power

## Solution: PCA Dimensionality Reduction

PCA reduces dimensionality by projecting features onto principal components that capture the most variance. This approach:

1. **Reduces overfitting** by eliminating low-variance dimensions
2. **Improves computational efficiency** with fewer features
3. **Decorrelates features** (especially with whitening)
4. **Preserves interpretability** (when applied only to embeddings)

## Implementation Details

### Module: `src/models/dimensionality_reduction.py`

The implementation provides:

- **`PCAConfig`**: Configuration dataclass for PCA parameters
- **`FeaturePCAReducer`**: Main class for applying PCA with train/test splitting
- **`analyze_feature_correlations`**: Utility to identify redundant features

### Key Features

1. **Separate PCA for embeddings vs other features**
   - Apply PCA only to semantic embeddings (384 dims)
   - Keep interpretable features (underwriter, technical) unchanged
   - Maintains economic interpretability

2. **Proper train/test splitting**
   - Fit PCA only on training data
   - Transform validation/test data using training PCA
   - Prevents data leakage

3. **Flexible configuration**
   - Specify variance threshold (e.g., 0.95 = retain 95% variance)
   - Or specify exact number of components (e.g., 50)
   - Optional whitening for decorrelation

4. **Comprehensive diagnostics**
   - Explained variance per component
   - Cumulative variance analysis
   - Feature correlation analysis
   - Dimensionality reduction metrics

## Usage

### Basic Usage in Training Pipeline

```python
from src.models.train_eval import train_and_evaluate
from src.models.dimensionality_reduction import PCAConfig

# Configure PCA
pca_config = PCAConfig(
    n_components=0.95,  # Retain 95% of variance
    apply_to_embeddings=True,  # Apply only to embeddings
    apply_to_all_features=False,
    whiten=False,
    random_state=42
)

# Train with PCA
results = train_and_evaluate(
    df=dataset,
    use_walk_forward=True,
    pca_config=pca_config
)
```

### Configuration Options

#### `PCAConfig` Parameters

- **`n_components`**: `int | float | None`
  - If `float` (0-1): Retain this fraction of variance (e.g., 0.95 = 95%)
  - If `int`: Use exactly this many components (e.g., 50)
  - If `None`: Use all components (no reduction)

- **`apply_to_embeddings`**: `bool`
  - `True`: Apply PCA only to embedding features (recommended)
  - `False`: Don't apply to embeddings separately

- **`apply_to_all_features`**: `bool`
  - `True`: Apply PCA to all features together
  - `False`: Keep non-embedding features unchanged (recommended)

- **`whiten`**: `bool`
  - `True`: Decorrelate components and normalize variance
  - `False`: Keep original variance scaling (recommended for elastic net)

- **`random_state`**: `int`
  - Random seed for reproducibility

### Recommended Configurations

#### Configuration 1: Conservative (Recommended Starting Point)
```python
PCAConfig(
    n_components=0.95,  # Retain 95% variance
    apply_to_embeddings=True,
    apply_to_all_features=False,
    whiten=False,
    random_state=42
)
```
- **Expected reduction**: 384 dims → ~80-120 dims
- **Preserves**: 95% of embedding variance
- **Keeps**: All other features unchanged

#### Configuration 2: Aggressive Reduction
```python
PCAConfig(
    n_components=0.90,  # Retain 90% variance
    apply_to_embeddings=True,
    apply_to_all_features=False,
    whiten=False,
    random_state=42
)
```
- **Expected reduction**: 384 dims → ~50-80 dims
- **Preserves**: 90% of embedding variance
- **Trade-off**: More reduction, slightly less information

#### Configuration 3: Fixed Components
```python
PCAConfig(
    n_components=50,  # Exactly 50 components
    apply_to_embeddings=True,
    apply_to_all_features=False,
    whiten=False,
    random_state=42
)
```
- **Fixed reduction**: 384 dims → 50 dims
- **Preserves**: ~85-90% of variance (typical)
- **Benefit**: Predictable dimensionality

#### Configuration 4: With Whitening
```python
PCAConfig(
    n_components=0.95,
    apply_to_embeddings=True,
    apply_to_all_features=False,
    whiten=True,  # Decorrelate and normalize
    random_state=42
)
```
- **Additional**: Decorrelates components
- **Benefit**: May improve elastic net performance
- **Note**: Changes feature scaling

## Running Experiments

### Quick Test (Single Configuration)

```bash
# Edit src/models/train_eval.py to set desired PCA config
python -m src.models.train_eval
```

### Comprehensive Experiments (Multiple Configurations)

```bash
# Run all PCA experiments
python examples/pca_experiments.py
```

This will run 6 experiments:
1. Baseline (no PCA)
2. PCA on embeddings (95% variance)
3. PCA on embeddings (90% variance)
4. PCA on embeddings (50 components)
5. PCA on embeddings (95% variance + whitening)
6. PCA on all features (95% variance)

Results saved to: `data/processed/pca_experiments/`

## Interpreting Results

### PCA Diagnostics Output

When PCA is applied, you'll see:

```
================================================================================
PCA DIMENSIONALITY REDUCTION
================================================================================
Total features: 420
  Embedding features: 384
  Other features: 36

Applying PCA to 384 embedding features...
  Original dimensions: 384
  Reduced dimensions: 87
  Reduction: 77.3%
  Explained variance: 95.00%

  Top 10 components explained variance:
    PC 1:  8.45% (cumulative:  8.45%)
    PC 2:  6.23% (cumulative: 14.68%)
    PC 3:  4.87% (cumulative: 19.55%)
    ...
================================================================================
```

### Key Metrics to Compare

1. **Sharpe Ratio**: Risk-adjusted returns (higher is better)
2. **R² Score**: Prediction accuracy (higher is better)
3. **Total Return**: Cumulative strategy return
4. **Max Drawdown**: Worst peak-to-trough decline (lower is better)
5. **Accuracy**: Classification accuracy (>0.5 is better than random)

### Expected Improvements

With PCA, you should see:
- ✓ **Reduced overfitting**: Better generalization to test set
- ✓ **Faster training**: Fewer features to process
- ✓ **More stable coefficients**: Less multicollinearity
- ✓ **Similar or better performance**: If variance threshold is appropriate

## Troubleshooting

### Issue: PCA reduces performance

**Possible causes:**
- Variance threshold too low (losing important information)
- Whitening not appropriate for elastic net
- Embeddings already well-regularized

**Solutions:**
- Increase `n_components` (e.g., 0.95 → 0.98)
- Disable whitening (`whiten=False`)
- Try applying PCA to all features instead

### Issue: Minimal dimensionality reduction

**Possible causes:**
- Embeddings have high variance across many dimensions
- Variance threshold too high

**Solutions:**
- Lower variance threshold (e.g., 0.95 → 0.90)
- Specify fixed number of components (e.g., 50)
- Check explained variance plot to find elbow

### Issue: Training takes longer with PCA

**Possible causes:**
- PCA fitting overhead for small datasets
- Not enough dimensionality reduction

**Solutions:**
- Use more aggressive reduction (lower variance threshold)
- PCA benefits increase with larger datasets
- Consider caching PCA transformations

## Technical Notes

### Data Leakage Prevention

The implementation ensures no data leakage:
1. PCA is **fit only on training data**
2. Validation/test data is **transformed** using training PCA
3. Separate PCA fitted for each walk-forward split

### Handling Non-Finite Values

The implementation automatically handles:
- `NaN` values → replaced with 0
- `inf` values → replaced with 0
- This ensures PCA can always fit

### Feature Naming Convention

After PCA transformation:
- Embedding PCA features: `pca_emb_0`, `pca_emb_1`, ...
- All-features PCA: `pca_0`, `pca_1`, ...
- Other features: Keep original names

## References

- **Scikit-learn PCA**: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
- **PCA Theory**: Jolliffe, I. T. (2002). Principal Component Analysis
- **Curse of Dimensionality**: Bellman, R. (1961). Adaptive Control Processes

## Next Steps

1. **Run baseline experiment** (no PCA) to establish benchmark
2. **Run PCA experiments** with different configurations
3. **Compare results** using experiment summary
4. **Select best configuration** based on test set performance
5. **Update default config** in `train_eval.py` if PCA improves results

## Contact

For questions or issues with PCA implementation, check:
- Code: `src/models/dimensionality_reduction.py`
- Training: `src/models/train_eval.py`
- Examples: `examples/pca_experiments.py`
