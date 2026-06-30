# Feature Expansion Changes

## Summary

Modified the model to include **ALL available features** before PCA reduction, addressing the issue where many created features were not being used.

## Changes Made

### 1. **Fixed Sentiment Feature Logic** (`src/features/advanced_text_features.py`)

**Before:**
```python
# Semantic embeddings (replaces simple sentiment)
if include_embeddings:
    # Add embeddings
else:
    # Fallback to lexicon-based sentiment
    sentiment_df = build_sentiment_features(df_news)
```

**After:**
```python
# Semantic embeddings
if include_embeddings:
    # Add embeddings

# Lexicon-based sentiment (can be used alongside embeddings for complementary signal)
sentiment_df = build_sentiment_features(df_news)
features.append(sentiment_df)
```

**Impact:** Sentiment features are now **always created** alongside embeddings, not as a fallback. They provide complementary lexicon-based signals that embeddings might miss.

---

### 2. **Expanded Model Features** (`src/models/train_eval.py`)

**Before:** Only 9 non-embedding features used (7 underwriters, 2 text complexity)

**After:** ALL available features dynamically included:

```python
# Basic text features (tf_* and tf_any_*)
pattern_features.extend([c for c in df.columns if c.startswith("tf_")])

# Sentiment features (sentiment_*)
pattern_features.extend([c for c in df.columns if c.startswith("sentiment_")])

# Text complexity features (text_*)
pattern_features.extend([c for c in df.columns if c.startswith("text_")])

# ALL underwriter features (ne_has_*)
pattern_features.extend([c for c in df.columns if c.startswith("ne_has_")])

# ALL deal type features (ne_deal_type_*)
pattern_features.extend([c for c in df.columns if c.startswith("ne_deal_type_")])

# Semantic embeddings (emb_*)
pattern_features.extend([c for c in df.columns if c.startswith("emb_")])

# Cluster features (cluster_*)
pattern_features.extend([c for c in df.columns if c.startswith("cluster_")])

# TF-IDF features (tfidf_*) - if available
pattern_features.extend([c for c in df.columns if c.startswith("tfidf_")])
```

**Impact:** Model now uses **ALL** created features instead of cherry-picking a subset.

---

### 3. **Enabled TF-IDF Features** (`src/features/build_dataset.py`)

**Before:**
```python
advanced_tf = build_all_advanced_features(
    df_news_overnight, 
    include_tfidf=False,  # Disabled
    include_embeddings=True,
    include_clustering=True
)
```

**After:**
```python
advanced_tf = build_all_advanced_features(
    df_news_overnight, 
    include_tfidf=True,  # Now enabled - PCA will reduce dimensions
    include_embeddings=True,
    include_clustering=True
)
```

**Impact:** TF-IDF features (top 50 terms) now included in feature set.

---

## Expected Feature Count Changes

### Before Modifications

| Feature Type | Count | Status |
|--------------|-------|--------|
| Price features | 3 | ✓ Used |
| Technical features | 18 | ✓ Used |
| Underwriter features | 7 | ✓ Used (partial) |
| Text complexity | 2 | ✓ Used (partial) |
| Embeddings | 384 | ✓ Used |
| Clusters | 13 | ✓ Used |
| **Basic text features** | 0 | ❌ Not used |
| **Sentiment features** | 0 | ❌ Not created |
| **Deal type features** | 0 | ❌ Not used |
| **TF-IDF features** | 0 | ❌ Not created |
| **TOTAL BEFORE PCA** | **~420** | |
| **AFTER PCA (95%)** | **~206** | |

### After Modifications

| Feature Type | Count | Status |
|--------------|-------|--------|
| Price features | 3 | ✓ Used |
| Technical features | 18 | ✓ Used |
| **Underwriter features** | **18** | ✓ **All used** |
| **Text complexity** | **11** | ✓ **All used** |
| Embeddings | 384 | ✓ Used |
| Clusters | 13 | ✓ Used |
| **Basic text features** | **12** | ✓ **Now used** |
| **Sentiment features** | **6** | ✓ **Now created & used** |
| **Deal type features** | **8** | ✓ **Now used** |
| **TF-IDF features** | **50** | ✓ **Now created & used** |
| **TOTAL BEFORE PCA** | **~523** | |
| **AFTER PCA (95%)** | **~250-300** (estimated) | |

---

## New Features Now Included

### Basic Text Features (12)
- `tf_has_offering_language`
- `tf_has_pricing_language`
- `tf_has_discount_language`
- `tf_has_size_mentioned`
- `tf_completion_wording`
- `tf_intention_wording`
- `tf_any_has_offering_language`
- `tf_any_has_pricing_language`
- `tf_any_has_discount_language`
- `tf_any_has_size_mentioned`
- `tf_any_completion_wording`
- `tf_any_intention_wording`

### Sentiment Features (6)
- `sentiment_positive_count`
- `sentiment_negative_count`
- `sentiment_net`
- `sentiment_ratio`
- `sentiment_has_positive`
- `sentiment_has_negative`

### Text Complexity Features (9 new)
- `text_body_length`
- `text_headline_words`
- `text_body_words`
- `text_total_words`
- `text_has_numbers`
- `text_has_dollar_sign`
- `text_has_percent`
- `text_exclamation_count`
- `text_question_count`

### Underwriter Features (11 new)
- `ne_has_jp_morgan`
- `ne_has_jpmorgan`
- `ne_has_citi`
- `ne_has_citigroup`
- `ne_has_bank_of_america`
- `ne_has_bofa`
- `ne_has_credit_suisse`
- `ne_has_deutsche_bank`
- `ne_has_jefferies`
- `ne_has_oppenheimer`
- `ne_has_any_major_underwriter`

### Deal Type Features (8 new)
- `ne_deal_type_registered_direct`
- `ne_deal_type_pipe`
- `ne_deal_type_atm`
- `ne_deal_type_secondary`
- `ne_deal_type_follow_on`
- `ne_deal_type_ipo`
- `ne_deal_type_convertible`
- `ne_deal_type_warrant`

### TF-IDF Features (50 new)
- `tfidf_<term>` for top 50 most important terms

---

## Why This Helps

1. **More Signal**: Previously unused features may contain valuable predictive information
2. **PCA Handles Dimensionality**: PCA will reduce ~523 features → ~250-300 while preserving 95% variance
3. **Complementary Information**: 
   - Sentiment lexicons capture different signals than embeddings
   - Deal type features provide explicit structure information
   - TF-IDF captures important specific terms
4. **Better Feature Selection**: Let PCA decide which variance matters, not manual selection

---

## How to Test

### Rebuild Dataset (Required)
```bash
# Dataset needs to be rebuilt to include new features
python -m src.features.build_dataset
```

### Run Training
```bash
# Run with PCA (default)
python -m src.models.train_eval
```

### Compare Results
The model will now show expanded feature counts in logs:
```
Selected XXX features for modeling:
  Semantic embeddings:    384
  TF-IDF features:         50
  Cluster features:        13
  Sentiment features:       6
  Basic text features:     12
  Text complexity:         11
  Underwriter features:    18
  Deal type features:       8
  Technical features:      18
  Price features:           3
```

Then PCA will reduce to ~250-300 features while preserving 95% variance.

---

## Expected Improvements

- **Better generalization**: More diverse features capture different aspects
- **Improved R² score**: More predictive information available
- **Better Sharpe ratio**: Richer feature set improves predictions
- **Maintained efficiency**: PCA keeps dimensionality manageable

---

## Rollback Instructions

If performance degrades, revert changes:

1. **Disable TF-IDF** in `src/features/build_dataset.py`:
   ```python
   include_tfidf=False
   ```

2. **Revert sentiment logic** in `src/features/advanced_text_features.py`:
   ```python
   # Put sentiment back in else block
   ```

3. **Use selective features** in `src/models/train_eval.py`:
   ```python
   # Manually specify features instead of pattern matching
   ```

4. **Rebuild dataset**:
   ```bash
   python -m src.features.build_dataset
   ```
