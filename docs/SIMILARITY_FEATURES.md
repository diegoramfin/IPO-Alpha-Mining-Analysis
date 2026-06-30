# Similarity-Based Features for News Analysis

## Overview

This document describes two advanced similarity-based feature systems implemented for the news analysis pipeline:

1. **Prototypical Scenario Similarity (Option 5a)**: Matches news to 35 predefined IPO/offering scenarios
2. **Temporal Novelty Detection**: Compares current news to recent history to detect fresh vs. repetitive information

Both systems leverage semantic embeddings and cosine similarity to create interpretable, predictive features.

---

## 1. Prototypical Scenario Similarity Features

### Concept

Creates reference embeddings for 35 prototypical IPO/offering scenarios (e.g., "dilutive discount offering", "strong institutional demand", "emergency capital raise") and computes cosine similarity scores between each news item and these prototypes.

### Benefits

- **Interpretability**: Each similarity score measures alignment with a known, labeled scenario
- **Pattern Recognition**: Captures recurring market patterns (bullish, bearish, neutral)
- **Domain Knowledge**: Encodes financial expertise into features
- **Dimensionality**: 35 interpretable features vs. 384 raw embeddings

### Prototype Categories

The 35 prototypes span four categories:

1. **Positive Scenarios** (10 prototypes)
   - Strong institutional demand with top-tier underwriters
   - IPO pricing above range
   - Premium valuation with strong market reception
   - Minimal dilution with institutional support
   - Strategic growth financing
   - Biotech breakthrough announcements
   - Strong revenue growth IPOs
   - Full greenshoe exercise
   - Institutional stake increases
   - Accretive acquisitions

2. **Negative Scenarios** (10 prototypes)
   - Dilutive discount offerings
   - Pricing below range
   - Emergency capital raises
   - High warrant coverage
   - Post-decline offerings
   - Multiple consecutive offerings
   - Steep discount registered directs
   - Unfavorable convertible terms
   - IPO withdrawals
   - Post-offering downgrades

3. **Neutral/Structural Scenarios** (10 prototypes)
   - At-the-market programs
   - Shelf registrations
   - Secondary offerings by shareholders
   - PIPE transactions
   - Standard convertible notes
   - Registered directs with existing investors
   - Clinical trial funding
   - Equity line financing
   - Warrant exercises
   - Stock splits

4. **Market Timing Scenarios** (5 prototypes)
   - Offerings during sector rallies
   - Post-earnings surprise raises
   - Favorable industry trend timing
   - Postponements due to volatility
   - Accelerated offerings on strength

### Generated Features

**Individual Similarity Scores** (35 features):
- `proto_sim_0` through `proto_sim_34`: Cosine similarity to each prototype (range: -1 to 1)

**Aggregate Statistics** (5 features):
- `proto_max_similarity`: Highest similarity to any prototype
- `proto_mean_similarity`: Average similarity across all prototypes
- `proto_std_similarity`: Standard deviation of similarities
- `proto_best_match_id`: ID of most similar prototype (0-34)
- `proto_high_match_count`: Number of prototypes with similarity > 0.7

**Total**: 40 features

### Usage Example

```python
from src.features.advanced_text_features import build_prototypical_scenario_features

# Assuming you have embeddings and news DataFrame
proto_features = build_prototypical_scenario_features(
    embeddings=embeddings_array,
    df_news=df_news,
    n_prototypes=35
)
```

### Aggregation Strategy

When aggregating multiple news items per trading day:
- **Individual similarities**: Mean across headlines
- **Aggregate statistics**: Mean across headlines
- **Best match ID**: Mode (most common prototype)

---

## 2. Temporal Novelty Detection Features

### Concept

Compares each news item to all previous news for the same symbol within a 10-day lookback window. Detects whether information is novel (fresh) or repetitive (similar to recent news).

### Benefits

- **Novelty Detection**: Fresh news may have stronger market impact
- **Repetition Filtering**: Identifies redundant information
- **Temporal Context**: Captures information decay over time
- **Symbol-Specific**: Comparisons within same ticker only

### How It Works

1. **Symbol Grouping**: Process each symbol independently
2. **Temporal Sorting**: Order news by timestamp
3. **Lookback Window**: For each item, compare to previous 10 days
4. **Similarity Computation**: Calculate cosine similarity to past embeddings
5. **Novelty Scoring**: `novelty_score = 1 - max_similarity_to_past`

### Generated Features

**Similarity Metrics** (3 features):
- `temporal_max_sim_to_past`: Highest similarity to any past news (0-1)
- `temporal_mean_sim_to_past`: Average similarity to past news
- `temporal_min_sim_to_past`: Lowest similarity to past news

**Novelty Indicators** (4 features):
- `temporal_num_similar_past`: Count of highly similar past items (>0.8 threshold)
- `temporal_is_novel`: Binary flag (1 = no similar past news, 0 = repetitive)
- `temporal_days_since_similar`: Days since most similar news
- `temporal_novelty_score`: Continuous novelty measure (0-1, higher = more novel)

**Categorical Levels** (3 features):
- `temporal_novelty_high`: Novelty score > 0.5
- `temporal_novelty_medium`: Novelty score 0.2-0.5
- `temporal_novelty_low`: Novelty score < 0.2

**Total**: 10 features

### Usage Example

```python
from src.features.advanced_text_features import build_temporal_novelty_features

# Requires timestamp and symbol columns in df_news
novelty_features = build_temporal_novelty_features(
    df_news=df_news,
    embeddings=embeddings_array,
    lookback_days=10
)
```

### Aggregation Strategy

When aggregating multiple news items per trading day:
- **Continuous metrics**: Mean across headlines
- **Binary indicators**: Max (any headline with high novelty = 1)

---

## Integration into Pipeline

### Automatic Integration

Both feature sets are automatically included when calling `build_all_advanced_features()`:

```python
from src.features.advanced_text_features import build_all_advanced_features

all_features = build_all_advanced_features(
    df_news=df_news,
    include_tfidf=True,
    include_embeddings=True,
    include_clustering=True,
    include_prototypes=True,      # Prototypical scenarios (default: True)
    include_temporal_novelty=True  # Temporal novelty (default: True)
)
```

### Feature Counts

With all features enabled:
- Semantic embeddings: 384 features
- Prototypical scenarios: 40 features
- Temporal novelty: 10 features
- Clustering: ~12 features
- Sentiment: 6 features
- Complexity: 11 features
- Named entities: ~30 features
- TF-IDF: 50 features (optional)

**Total**: ~543 features (before PCA dimensionality reduction)

### Dataset Building

The features are automatically integrated into `build_dataset.py`:

```python
from src.features.build_dataset import build_dataset

df, df_overnight = build_dataset(
    project_root=project_root,
    output_dir=output_dir
)
# Prototypical and temporal features are included automatically
```

---

## Evaluation Metrics

### Prototypical Scenario Matching

The implementation logs:
- Mean/median/std of max similarity scores
- Most common prototype matches (top 5)
- Percentage of news with strong matches (>0.7)
- Distribution of best match IDs

### Temporal Novelty Detection

The implementation logs:
- Percentage of novel vs. repetitive items
- Mean/median similarity to past news
- Novelty score distribution (high/medium/low)
- Mean days since similar news
- Count of items with recent similar news (<3 days)

---

## Interpretability Examples

### Prototypical Features

A news item with:
- `proto_sim_0 = 0.85` (strong institutional demand) → Likely bullish
- `proto_sim_10 = 0.82` (dilutive discount) → Likely bearish
- `proto_best_match_id = 0` → Best matches positive scenario

### Temporal Features

A news item with:
- `temporal_novelty_score = 0.9` → Fresh information, likely higher impact
- `temporal_is_novel = 1` → No similar news in past 10 days
- `temporal_days_since_similar = 8.5` → Last similar news was 8.5 days ago

---

## Testing

Run the validation script to test the features:

```bash
python examples/test_similarity_features.py
```

This will:
1. Create synthetic test data
2. Generate prototypical scenario features
3. Generate temporal novelty features
4. Test integrated pipeline
5. Report feature counts and sample results

---

## Performance Considerations

### Computational Cost

- **Prototypical Features**: O(n × 35) similarity computations (fast)
- **Temporal Novelty**: O(n²) per symbol in worst case (slower for symbols with many news items)

### Optimization Tips

1. **Batch Processing**: Embeddings are computed in batches of 32
2. **Symbol Grouping**: Temporal novelty processes symbols independently
3. **Lookback Window**: Reduce from 10 to 5 days if performance is critical
4. **Prototype Count**: Reduce from 35 to 20 if needed

### Memory Usage

- Embeddings: ~1.5 KB per news item (384 dimensions × 4 bytes)
- Similarity matrices: Temporary, released after computation
- Features: ~200 bytes per news item (50 features × 4 bytes)

---

## Future Enhancements

### Potential Improvements

1. **Dynamic Prototypes**: Learn prototypes from data using clustering
2. **Weighted Similarity**: Weight prototypes by historical predictive power
3. **Cross-Symbol Novelty**: Compare news across related symbols
4. **Sector-Specific Prototypes**: Different prototypes for biotech vs. tech
5. **Temporal Decay**: Weight recent news more heavily in novelty calculation

### Research Questions

1. Do prototypical features improve model performance vs. raw embeddings?
2. What is the optimal lookback window for novelty detection?
3. Which prototype scenarios are most predictive of returns?
4. Does novelty interact with sentiment (novel negative news = stronger impact)?

---

## References

### Related Documentation

- `PCA_IMPLEMENTATION.md`: Dimensionality reduction for high-dimensional features
- `FEATURE_EXPANSION_CHANGES.md`: Overview of all feature engineering changes
- `advanced_text_features.py`: Implementation source code

### Key Functions

- `build_prototypical_scenario_features()`: Generate prototype similarity features
- `build_temporal_novelty_features()`: Generate temporal novelty features
- `build_all_advanced_features()`: Integrated feature pipeline
- `build_sentence_embeddings()`: Generate semantic embeddings (prerequisite)

---

## Summary

The similarity-based features provide:

✅ **Interpretability**: Clear mapping to financial scenarios  
✅ **Novelty Detection**: Distinguish fresh vs. repetitive news  
✅ **Pattern Recognition**: Capture recurring market dynamics  
✅ **Predictive Power**: Alignment with known bullish/bearish patterns  
✅ **Temporal Context**: Account for information decay over time  

These features complement raw embeddings by adding domain knowledge and temporal awareness to the news analysis pipeline.
