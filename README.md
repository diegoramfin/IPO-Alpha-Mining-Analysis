# News Trading Project

A production-ready machine learning pipeline that analyzes news sentiment and market data to generate trading signals using 5 optimized models.

## 🚀 Features

- **Hybrid Sentiment Analysis**: Combines lexicon-based and FinBERT approaches
- **5 Production Models**: LogisticRegression, GradientBoosting, HistGradientBoosting, RandomForest, XGBoost
- **Advanced Feature Engineering**: Technical indicators, text embeddings, sentiment features
- **Walk-Forward Validation**: Robust temporal validation with multiple splits
- **Position Sizing**: Paleologo risk parity and mean-variance optimization
- **Production Pipeline**: Single command execution with comprehensive error handling

## 📦 Installation

### Using UV (Recommended)

```bash
# Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone <repository-url>
cd news-project
./setup_uv.sh
```

### Optional Dependencies

- `finbert`: Advanced sentiment analysis with transformer models
```bash
pip install -e ".[finbert]"
```

## 🎯 Quick Start

```bash
# 1. Build the dataset
python -m src.features.data_pipeline

# 2. Run the production pipeline
./run_pipeline.sh
```

## 📊 Model Performance

The pipeline evaluates 5 production models using walk-forward validation:

| Model | Type | Strength |
|-------|------|----------|
| LogisticRegression | Linear | Interpretable baseline |
| GradientBoosting | Ensemble | Non-linear patterns |
| HistGradientBoosting | Ensemble | Fast, handles missing values |
| RandomForest | Ensemble | Robust, feature importance |
| XGBoost | Ensemble | Performance optimized |

### Leakage-Free Baseline (HistGradientBoosting)

Walk-forward validation results after removing target leakage and
market feature leakage (WO-029/030):
- **Sharpe Ratio**: 0.27
- **Accuracy**: 56.7%
- **F1 Score**: 0.539

The previous values (Sharpe 0.66, Acc 74.5%, F1 0.733) were from
before market feature leakage was discovered and fixed.

## 🏗️ Architecture

### Core Pipeline
- **Single Entry Point**: `run_pipeline.sh`
- **Multi-Model Training**: `src/models/train_models.py`
- **Feature Engineering**: `src/features/build_dataset.py`
- **Position Sizing**: `src/models/position_sizing.py`

### Key Components
- **Sentiment Analysis**: Hybrid lexicon + FinBERT approach
- **Feature Selection**: PCA for dimensionality reduction
- **Model Optimization**: Optuna hyperparameter tuning
- **Risk Management**: Paleologo position sizing heuristics

## 🧪 Development

```bash
# Install development dependencies
uv sync --group dev

# Run tests
uv run pytest

# Format code (Black applied automatically)
uv run black src/ tests/ eda/

# Lint code
uv run flake8 src/ tests/ eda/ --max-line-length=79
```

## 📁 Project Structure

```
src/
├── features/           # Feature engineering
│   ├── data_pipeline.py        # Main dataset building
│   ├── sentiment_analysis.py   # FinBERT sentiment features
│   ├── text_features.py        # Advanced text features (embeddings)
│   ├── basic_text_features.py  # Basic text processing
│   ├── market_features.py      # Technical indicators & market data
│   ├── deal_features.py        # IPO/deal specific features
│   └── data_validation.py      # Data quality checks
├── models/             # ML models and training
│   ├── pipeline.py             # Main training pipeline
│   ├── model_factory.py        # Model configurations & training utilities
│   ├── portfolio_management.py # Position sizing & risk management
│   ├── performance_metrics.py  # Performance calculation utilities
│   └── feature_engineering.py  # PCA & dimensionality reduction
├── analysis/           # Results analysis and visualization
│   ├── model_evaluation.py     # Results analysis & comparison
│   └── visualization.py        # All plotting utilities
└── utils/              # Utilities and run management
    └── run_manager.py
```

## 📈 Output Structure

Results are saved to `data/runs/compare/<timestamp>/`:
- `multi_model_comparison.csv`: Model performance metrics
- `run.log`: Complete pipeline execution log
- `plots/`: Model prediction visualizations

## 🔧 Configuration

Key configuration options:
- **PCA Components**: 90% variance explained
- **Position Sizing**: Risk parity with 30% max position
- **Optuna Trials**: 3 trials per model (configurable)
- **Walk-Forward Splits**: 2 temporal validation splits with 7-day purge gaps

## 🚨 Production Features

- **Error Handling**: Comprehensive error catching and logging
- **Data Validation**: Required column checks and data quality validation
- **Resource Management**: OpenMP threading optimization
- **Reproducibility**: Fixed random seeds and deterministic behavior
- **Monitoring**: Performance metrics and execution tracking

## 📝 What Was Removed

To simplify and productionalize the codebase:
- ❌ GMM (Gaussian Mixture Models) - removed complexity
- ❌ LightGBM & CatBoost - problematic dependencies
- ❌ ExtraTrees, AdaBoost, MLP - redundant models
- ❌ Dual pipeline confusion - single production pipeline
- ❌ Dead code and unused imports

## 🎯 Target Prediction

**Task**: 3-class categorical prediction of intraday stock returns
- **Class 0**: Strong Down (< -2%)
- **Class 1**: Neutral (-2% to +2%)  
- **Class 2**: Strong Up (> +2%)

**Features**: News sentiment, technical indicators, market data
**Evaluation**: Sharpe ratio, accuracy, F1-score with walk-forward validation

## 📄 License

MIT License
