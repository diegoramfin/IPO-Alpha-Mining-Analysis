# IPO Stock Price Prediction with Advanced NLP

This project predicts IPO stock price movements using advanced NLP features including semantic embeddings and K-Means clustering on financial news.

## Features

- **Semantic Embeddings**: 384-dimensional sentence embeddings using SentenceTransformer
- **PCA Dimensionality Reduction**: Optional PCA to reduce embedding dimensions while retaining 95% variance
- **K-Means Clustering**: Discovers 8 news topic clusters for topic-based sentiment analysis
- **Technical Analysis**: 28 technical indicators including volatility, momentum, and gap features
- **Named Entity Recognition**: Extracts underwriter and financial institution mentions
- **Text Complexity**: Analyzes headline and body text characteristics

## Environment Setup

This project uses an isolated Conda environment named `trading` to ensure reproducibility and avoid conflicts with your base Python installation.

### Quick Start

1. **Create the environment** (first time only):
   ```bash
   bash setup_env.sh
   ```

2. **Activate the environment**:
   ```bash
   conda activate trading
   ```

3. **Run the pipeline**:
   ```bash
   bash run_pipeline.sh
   ```

### Manual Environment Setup

If you prefer manual setup:

```bash
# Create environment from specification
conda env create -f environment.yml

# Activate environment
conda activate trading

# Verify installation
python -c "import sentence_transformers; import sklearn; print('Environment ready!')"
```

### Updating the Environment

To update dependencies after modifying `environment.yml`:

```bash
conda env update -n trading -f environment.yml --prune
```

### Removing the Environment

To completely remove the environment:

```bash
conda deactivate
conda env remove -n trading
```

## Project Structure

```
.
├── data/
│   ├── raw/              # Raw price and news data
│   ├── processed/        # Generated datasets and results
│   └── plots/            # Performance visualizations
├── src/
│   ├── features/         # Feature engineering modules
│   │   ├── advanced_text_features.py  # NLP features (embeddings, clustering)
│   │   ├── build_dataset.py           # Dataset construction
│   │   └── technical_features.py      # Technical indicators
│   └── models/
│       └── train_eval.py              # Model training and evaluation
├── environment.yml       # Conda environment specification
├── requirements.txt      # Pip requirements (legacy)
├── setup_env.sh         # Environment setup script
└── run_pipeline.sh      # Full pipeline execution
```

## Pipeline Overview

### 1. Dataset Construction
- Loads price and news data
- Aligns news to trading days
- Filters overnight news (4pm-9:30am window)
- Builds text features with semantic embeddings and clustering
- Aggregates features by (symbol, trading_date)

### 2. Feature Engineering

**Advanced Text Features (434 total)**:
- 384 semantic embeddings from `all-MiniLM-L6-v2`
- 9 clustering features (8 topic clusters + cluster_id)
- 4 cluster sentiment features (mean, std, is_bullish, is_bearish)
- 11 text complexity metrics
- 26 named entity features

**Technical Features (28 total)**:
- Volatility regime indicators
- Momentum signals
- High/low tracking
- Gap analysis
- Volume metrics

### 3. Model Training
- ElasticNet regression with L1 regularization
- Walk-forward validation
- Feature selection via regularization path
- Baseline comparisons (always_long, always_short, gap_direction)

## Model Performance

**Test Set Results**:
- Sharpe Ratio: 6.20 (annualized)
- Mean Return: +0.0409
- Hit Rate: 68.4%
- Accuracy: 68.9%
- Precision: 55.5%
- Recall: 55.9%

**Key Finding**: Model outperforms "always short" baseline by +0.0709 Sharpe points

## Key Dependencies

- Python 3.11
- scikit-learn >= 1.0.0
- sentence-transformers >= 2.2.0
- threadpoolctl >= 3.0.0 (fixes clustering compatibility)
- pandas, numpy, scipy
- matplotlib, seaborn, plotly
- nltk

## Notes

- **Threading**: The project sets `OMP_NUM_THREADS=1` to avoid MPS segfaults on macOS during K-Means clustering
- **Device**: SentenceTransformer uses MPS (Metal Performance Shaders) on Apple Silicon for faster embedding generation
- **Data Leakage**: Pipeline includes strict checks to prevent overnight news from leaking future information

## Troubleshooting

### Clustering Segfaults
If you encounter segmentation faults during clustering:
1. Ensure `threadpoolctl >= 3.0.0` is installed
2. The project automatically sets `OMP_NUM_THREADS=1` to prevent this

### Environment Issues
If packages are missing or incompatible:
```bash
# Remove and recreate environment
conda deactivate
conda env remove -n trading
bash setup_env.sh
```

### Memory Issues
For large datasets, consider:
- Reducing `n_clusters` in `AdvancedTextConfig`
- Disabling TF-IDF features (already disabled by default)
- Processing data in batches

## PCA Dimensionality Reduction

The model now supports PCA to reduce the 384 embedding dimensions while preserving variance. This can improve elastic net performance by reducing overfitting.

### Quick Start

**Enable PCA** (already enabled by default in `src/models/train_eval.py`):
```python
pca_config = PCAConfig(
    n_components=0.95,  # Retain 95% of variance
    apply_to_embeddings=True,
    apply_to_all_features=False,
    whiten=False,
    random_state=42
)
```

**Run experiments** to compare configurations:
```bash
python examples/pca_experiments.py
```

**Disable PCA** (baseline):
```python
pca_config = None
```

### Expected Results
- **Dimensionality**: 384 dims → ~80-120 dims (77% reduction)
- **Variance preserved**: 95%
- **Benefits**: Reduced overfitting, faster training, better generalization

See `docs/PCA_QUICK_START.md` for quick reference or `docs/PCA_IMPLEMENTATION.md` for full details.

## Future Enhancements

- [x] PCA dimensionality reduction for embeddings
- [ ] Compute cluster sentiment from actual historical returns (currently placeholder)
- [ ] Add more clustering algorithms (HDBSCAN, Gaussian Mixture)
- [ ] Implement attention-based feature weighting
- [ ] Add real-time prediction API
- [ ] Expand to more asset classes beyond IPOs
