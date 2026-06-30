# GMM Features - Quick Start Guide

## What You Get

Gaussian Mixture Models (GMM) detect market regimes and generate features that help your AutoML models understand different market states.

## 5-Minute Setup

### 1. Run the Test Script

```bash
python examples/test_gmm_features.py
```

This will:
- Load your dataset
- Detect 3 market regimes using GMM
- Train all your models with GMM features
- Save results to `data/processed/gmm_model_comparison.csv`

### 2. Compare Results

Compare with baseline (no GMM):
```bash
# Run baseline
python -m src.models.compare_models

# Run with GMM
python examples/test_gmm_features.py

# Compare Sharpe ratios, R², and IC
```

### 3. Customize (Optional)

Edit `examples/test_gmm_features.py`:

```python
# Try different numbers of regimes
gmm_config = GMMConfig(
    n_components=4,  # Change from 3 to 4 regimes
)

# Or focus on specific features
gmm_config = GMMConfig(
    n_components=3,
    use_price_features=True,
    use_volatility_features=True,
    use_sentiment_features=False,  # Disable sentiment
    use_technical_features=True,
)
```

## What GMM Features Look Like

For `n_components=3`, you get ~15 features:

```
gmm_regime_0_prob        # Probability of regime 0 (e.g., low volatility)
gmm_regime_1_prob        # Probability of regime 1 (e.g., medium volatility)
gmm_regime_2_prob        # Probability of regime 2 (e.g., high volatility)
gmm_regime_id            # Most likely regime {0, 1, 2}
gmm_regime_0_onehot      # Binary: in regime 0?
gmm_regime_1_onehot      # Binary: in regime 1?
gmm_regime_2_onehot      # Binary: in regime 2?
gmm_log_likelihood       # Anomaly score (lower = unusual)
gmm_likelihood           # Normalized likelihood
gmm_regime_0_distance    # Distance to regime 0 center
gmm_regime_1_distance    # Distance to regime 1 center
gmm_regime_2_distance    # Distance to regime 2 center
gmm_regime_entropy       # Uncertainty in regime assignment
gmm_regime_confidence    # Confidence in regime assignment
```

## Use in Your Own Code

```python
from src.models.compare_models import compare_models_walk_forward
from src.features.gmm_features import GMMConfig

# Load your data
df = pd.read_csv("data/processed/dataset_news_days.csv.gz")

# Configure GMM
gmm_config = GMMConfig(n_components=3)

# Run models with GMM features
results = compare_models_walk_forward(
    df,
    gmm_config=gmm_config,  # Add this parameter
    optimize_thresholds=True,
    include_ensemble=True
)
```

## Key Points

✅ **No Data Leakage**: GMM fitted only on training data  
✅ **Works with All Models**: XGBoost, LightGBM, CatBoost, RandomForest, etc.  
✅ **Combines with PCA**: Use both for best results  
✅ **Automatic**: No manual regime labeling needed  

## Troubleshooting

**"GMM not converging"**
```python
gmm_config = GMMConfig(max_iter=200, n_init=20)
```

**"Too slow"**
```python
gmm_config = GMMConfig(n_components=2)  # Fewer regimes
```

**"Want more regimes"**
```python
gmm_config = GMMConfig(n_components=5)  # More granular
```

## Next Steps

1. Run `python examples/test_gmm_features.py`
2. Check logs for regime statistics
3. Compare performance with/without GMM
4. Experiment with `n_components` (2, 3, 4, 5)
5. Read full docs: `docs/GMM_FEATURES.md`
