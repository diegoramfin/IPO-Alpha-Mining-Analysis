# Gaussian Mixture Model (GMM) Features for Regime Detection

## Overview

This implementation adds Gaussian Mixture Model (GMM) features to your machine learning pipeline for market regime detection. GMMs are probabilistic models that can identify different market states and provide rich features for AutoML models.

## What are GMM Features?

Gaussian Mixture Models assume that data comes from a mixture of several Gaussian distributions. In financial markets, this translates to different "regimes" such as:

- **Low volatility regime**: Calm markets with small price movements
- **High volatility regime**: Turbulent markets with large swings
- **Trending regime**: Directional price movements
- **Mean-reverting regime**: Oscillating around a mean

## Key Benefits

### 1. **Regime Detection**
GMMs automatically identify different market states without supervision. This is valuable because:
- Different trading strategies work better in different regimes
- Models can learn regime-specific patterns
- Helps with risk management and position sizing

### 2. **Probabilistic Features**
Unlike hard clustering (K-means), GMMs provide:
- **Soft assignments**: Probability of belonging to each regime
- **Uncertainty measures**: Entropy of regime distribution
- **Anomaly detection**: Log-likelihood scores for unusual observations

### 3. **No Data Leakage**
The implementation is designed to prevent data leakage:
- GMM is fitted **only** on training data
- Validation and test data are transformed using the fitted GMM
- Walk-forward validation ensures temporal integrity

### 4. **Works with AutoML**
GMM features integrate seamlessly with your existing models:
- Tree-based models (XGBoost, LightGBM, CatBoost, RandomForest)
- Gradient boosting models
- Linear models (ElasticNet, Ridge, Lasso)
- Neural networks

## Features Generated

The GMM feature engineer generates multiple types of features:

### 1. Regime Probabilities (Soft Clustering)
```
gmm_regime_0_prob: Probability of being in regime 0 [0, 1]
gmm_regime_1_prob: Probability of being in regime 1 [0, 1]
gmm_regime_2_prob: Probability of being in regime 2 [0, 1]
```

### 2. Regime Assignment (Hard Clustering)
```
gmm_regime_id: Most likely regime ID {0, 1, 2, ...}
gmm_regime_0_onehot: Binary indicator for regime 0
gmm_regime_1_onehot: Binary indicator for regime 1
gmm_regime_2_onehot: Binary indicator for regime 2
```

### 3. Anomaly Detection
```
gmm_log_likelihood: Log-likelihood of observation (lower = more anomalous)
gmm_likelihood: Normalized likelihood (higher = more typical)
```

### 4. Distance Metrics
```
gmm_regime_0_distance: Mahalanobis distance to regime 0 center
gmm_regime_1_distance: Mahalanobis distance to regime 1 center
gmm_regime_2_distance: Mahalanobis distance to regime 2 center
```

### 5. Uncertainty Measures
```
gmm_regime_entropy: Entropy of regime probability distribution (higher = more uncertain)
gmm_regime_confidence: Maximum regime probability (higher = more confident)
```

## Usage

### Basic Usage

```python
from src.models.compare_models import compare_models_walk_forward
from src.features.gmm_features import GMMConfig

# Configure GMM
gmm_config = GMMConfig(
    n_components=3,  # Number of regimes to detect
    covariance_type='full',  # 'full', 'tied', 'diag', or 'spherical'
    random_state=42
)

# Run model comparison with GMM features
results = compare_models_walk_forward(
    df,
    gmm_config=gmm_config,  # Enable GMM features
    optimize_thresholds=True,
    include_ensemble=True
)
```

### Advanced Configuration

```python
gmm_config = GMMConfig(
    # Model parameters
    n_components=4,  # Try 2-5 regimes
    covariance_type='full',  # Full captures correlations
    max_iter=100,
    n_init=10,
    random_state=42,
    
    # Feature selection for regime detection
    use_price_features=True,  # Gap returns, absolute returns
    use_volatility_features=True,  # Historical volatility
    use_sentiment_features=True,  # News sentiment
    use_technical_features=True,  # Technical indicators
    
    # Output features
    include_probabilities=True,  # Regime probabilities
    include_regime_id=True,  # Hard assignments
    include_log_likelihood=True,  # Anomaly scores
    include_mahalanobis=True,  # Distance metrics
)
```

### Run Test Script

```bash
# Test GMM features with your models
python examples/test_gmm_features.py
```

## Configuration Parameters

### Model Parameters

- **`n_components`** (int, default=3): Number of regimes to detect
  - Start with 2-3 for simple regime detection
  - Try 4-5 for more granular regime identification
  - Higher values may overfit

- **`covariance_type`** (str, default='full'): Type of covariance matrix
  - `'full'`: Each regime has its own full covariance matrix (captures all correlations)
  - `'tied'`: All regimes share the same covariance matrix
  - `'diag'`: Diagonal covariance (assumes features are independent)
  - `'spherical'`: Single variance per regime (simplest)

- **`max_iter`** (int, default=100): Maximum EM iterations
- **`n_init`** (int, default=10): Number of initializations (best is kept)
- **`random_state`** (int, default=42): Random seed for reproducibility

### Feature Selection

Control which features are used for regime detection:

- **`use_price_features`** (bool, default=True): Gap returns, absolute returns
- **`use_volatility_features`** (bool, default=True): Historical volatility measures
- **`use_sentiment_features`** (bool, default=True): News sentiment scores
- **`use_technical_features`** (bool, default=True): Technical indicators (RSI, MACD, etc.)

### Output Features

Control which GMM features are generated:

- **`include_probabilities`** (bool, default=True): Soft regime assignments
- **`include_regime_id`** (bool, default=True): Hard regime assignments
- **`include_log_likelihood`** (bool, default=True): Anomaly detection scores
- **`include_mahalanobis`** (bool, default=True): Distance to regime centers

## Best Practices

### 1. Start Simple
- Begin with `n_components=2` or `3`
- Use `covariance_type='full'` for maximum flexibility
- Enable all output features initially

### 2. Experiment with Number of Regimes
```python
# Try different numbers of regimes
for n in [2, 3, 4, 5]:
    gmm_config = GMMConfig(n_components=n)
    results = compare_models_walk_forward(df, gmm_config=gmm_config)
    # Compare performance
```

### 3. Analyze Regime Characteristics
The logs will show regime statistics:
```
Regime 0: 450 samples (35.2%)
Regime 1: 520 samples (40.6%)
Regime 2: 310 samples (24.2%)
```

### 4. Combine with PCA
GMM features work well with PCA for dimensionality reduction:
```python
results = compare_models_walk_forward(
    df,
    pca_config=PCAConfig(n_components=0.95),
    gmm_config=GMMConfig(n_components=3)
)
```

### 5. Use with Hyperparameter Tuning
```python
results = compare_models_walk_forward(
    df,
    gmm_config=GMMConfig(n_components=3),
    optuna_config=OptunaConfig(n_trials=50)
)
```

## Avoiding Data Leakage

The implementation ensures no data leakage through:

1. **Walk-Forward Validation**: GMM is fitted on training data only
2. **Proper Transformation**: Validation/test data use the fitted GMM
3. **Feature Scaling**: StandardScaler fitted on training data
4. **Temporal Integrity**: Respects time-series nature of data

Example of proper usage:
```python
# CORRECT: Fit on train, transform val/test
train_gmm, val_gmm, test_gmm = add_gmm_features_walk_forward(
    train, val, test, feature_cols, gmm_config
)

# INCORRECT: Fitting on all data (causes leakage)
# Don't do this!
```

## Integration with Existing Pipeline

GMM features are added **before** PCA in the pipeline:

```
Raw Features → GMM Features → PCA (optional) → Model Training
```

This order ensures:
1. GMM operates on interpretable features
2. PCA can reduce dimensionality of combined features
3. Models receive rich, regime-aware features

## Interpretation

### Regime Probabilities
- High probability in one regime: Clear regime identification
- Distributed probabilities: Transition between regimes
- Use for regime-specific strategies

### Anomaly Scores
- Low log-likelihood: Unusual market conditions
- Can trigger risk management rules
- Useful for position sizing

### Distance Metrics
- Distance to regime centers: How typical is this observation?
- Can identify regime transitions
- Useful for confidence weighting

## Performance Considerations

- **Training Time**: GMM fitting adds ~1-5 seconds per split
- **Memory**: Minimal overhead (~10-20 features added)
- **Convergence**: Usually converges in 20-50 iterations
- **Scalability**: Works well with 100-10,000 samples

## Troubleshooting

### GMM Not Converging
```python
# Increase iterations or initializations
gmm_config = GMMConfig(
    max_iter=200,
    n_init=20
)
```

### Too Many/Few Regimes
```python
# Use BIC/AIC to select optimal number
# (Future enhancement - currently manual tuning)
```

### Poor Performance
- Try different `n_components` values
- Adjust feature selection (use_*_features)
- Check regime balance in logs
- Consider simpler covariance type

## References

- [Scikit-learn GMM Documentation](https://scikit-learn.org/stable/modules/mixture.html)
- [GMM for Financial Regime Detection](https://towardsdatascience.com/3-use-cases-for-gaussian-mixture-model-gmm-72951fcf8363)

## Future Enhancements

Potential improvements:
- Automatic regime number selection (BIC/AIC)
- Regime transition features
- Time-varying GMM (regime evolution)
- Hierarchical regime detection
- Regime-specific model ensembles
