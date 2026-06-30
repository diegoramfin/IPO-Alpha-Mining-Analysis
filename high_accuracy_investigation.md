# High Accuracy Investigation Report

## Executive Summary

**CRITICAL FINDING**: Your extremely high accuracy is likely caused by **overfitting with too many features** rather than data leakage. The codebase has excellent data leakage prevention, but the **feature-to-sample ratio is dangerously high**.

## Key Findings

### ✅ DATA LEAKAGE ASSESSMENT: CLEAN
- **r_CO ↔ r_OC correlation**: 0.0455 (very low, no leakage concern)
- **Cluster sentiment features**: All zeros (placeholder values, no leakage)
- **Target variable construction**: Correct (r_OC = intraday return)
- **Temporal controls**: Excellent (walk-forward validation, proper shifting)
- **No suspicious features**: No features with >0.8 correlation to target found

### ⚠️ REAL ISSUE: OVERFITTING RISK

**The Problem:**
- **730 features** for only **1,025 samples**
- **Feature-to-sample ratio**: 1:1.4 (should be at least 1:10, ideally 1:20+)
- **High-dimensional space**: Models can memorize patterns rather than learn

**Evidence:**
1. **Class imbalance**: {0: 560, 1: 203, 2: 262} - Class 1 (Neutral) underrepresented
2. **Many embedding features**: High-dimensional semantic features (emb_0, emb_1, etc.)
3. **Complex interactions**: Gap × sentiment, volatility × news volume interactions
4. **Small dataset**: Only ~3 years of data (2021-2024)

## Root Cause Analysis

### 1. **Feature Explosion**
```python
# From your data_pipeline.py
advanced_tf = build_all_advanced_features(
    df_news_overnight,
    include_tfidf=True,      # High-dimensional
    include_embeddings=True, # Very high-dimensional  
    include_clustering=True, # More features
    include_prototypes=True, # Even more features
    include_temporal_novelty=True, # Additional features
)
```

### 2. **Insufficient Regularization**
- 730 features need strong regularization
- Default model parameters may be insufficient
- PCA dimensionality reduction may not be aggressive enough

### 3. **Class Imbalance**
- Class 1 (Neutral): Only 19.8% of samples
- Models may learn to predict extremes (0 or 2) more easily
- Accuracy metric can be misleading with imbalanced data

## Immediate Actions Required

### 🚨 HIGH PRIORITY: Fix Overfitting

1. **Reduce Feature Dimensionality**
   ```python
   # In your PCA config, be more aggressive
   pca_config = PCAConfig(
       n_components=50,  # Reduce from default (likely 200+)
       variance_threshold=0.90,  # Lower threshold
   )
   ```

2. **Enable Strong Regularization**
   ```python
   # For tree-based models
   model_config.max_depth = 3  # Reduce depth
   model_config.min_samples_leaf = 20  # Increase minimum samples
   
   # For linear models  
   model_config.alpha = 1.0  # Strong L1/L2 regularization
   ```

3. **Use Proper Cross-Validation**
   - Your walk-forward validation is good
   - But ensure models aren't peeking across splits

### 🔍 INVESTIGATION: Verify Model Performance

1. **Check Feature Importance**
   ```python
   # Are top features meaningful or noise?
   model.feature_importances_
   ```

2. **Validate with Simpler Model**
   - Test with just 10-20 basic features
   - Compare performance - should be similar if model is robust

3. **Check Learning Curves**
   - Plot training vs validation performance
   - Large gap indicates overfitting

### 📊 METRIC RECOMMENDATIONS

**Stop using raw accuracy** - it's misleading with imbalanced data:

```python
# Use these instead:
- F1-score (weighted)
- Balanced accuracy  
- Confusion matrix analysis
- Precision/Recall per class
- Sharpe ratio of strategy returns
```

## Specific Recommendations

### 1. **Feature Engineering Cleanup**
```python
# Start simple, then add complexity:
basic_features = [
    "r_CO",                    # Gap return (known at open)
    "vol20_cc",               # Volatility  
    "num_headlines",          # News volume
    "sentiment_net",          # Sentiment
    "gap_sentiment_interaction", # Key interaction
]

# Only add advanced features if basic model works
```

### 2. **Model Configuration**
```python
# Conservative settings to prevent overfitting
conservative_config = {
    "max_depth": 3,
    "min_samples_leaf": 20,
    "max_features": "sqrt",  # Limit features per split
    "n_estimators": 100,      # Fewer trees
}
```

### 3. **Validation Strategy**
```python
# Add temporal purging to walk-forward splits
def purged_walk_forward_splits(df, purge_days=5):
    # Ensure no overlap between train and validation
    # Add 5-day buffer between splits
```

## Expected Performance

**Realistic expectations for financial prediction:**
- **Accuracy**: 45-55% (for 3-class problem)
- **F1-score**: 0.3-0.5 (depending on class balance)
- **Sharpe ratio**: 0.5-1.5 (good for intraday strategy)

**If you're getting >70% accuracy**, something is wrong - likely overfitting.

## Next Steps

1. **Run simplified model** with 10-20 basic features
2. **Compare performance** - should drop significantly if overfitting
3. **Gradually add features** and monitor validation performance
4. **Implement proper regularization** and cross-validation
5. **Focus on Sharpe ratio** rather than accuracy

## Conclusion

Your codebase has **excellent data leakage prevention** - this is not the problem. The issue is **classic overfitting** due to too many features for the sample size. The solution is to **dramatically reduce feature dimensionality** and **use stronger regularization**.

The good news: Once you fix the overfitting, your models should be more robust and actually work in live trading.
