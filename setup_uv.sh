#!/bin/bash
# UV Setup Script for News Trading Project

set -e

echo "🚀 Setting up UV package management for News Trading Project..."

# Check if UV is installed
if ! command -v uv &> /dev/null; then
    echo "📦 Installing UV..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
else
    echo "✅ UV already installed"
    source $HOME/.local/bin/env
fi

# Clean any existing environment
echo "🧹 Cleaning existing environment..."
rm -rf .venv

# Create isolated UV environment (away from conda)
echo "🔧 Creating UV virtual environment..."
unset CONDA_DEFAULT_ENV CONDA_PREFIX 2>/dev/null || true
uv venv --python 3.11

# Activate environment
echo "⚡ Activating environment..."
source .venv/bin/activate

# Install core dependencies
echo "📚 Installing core dependencies..."
uv pip install "numpy<2.0" pandas scipy scikit-learn matplotlib seaborn
uv pip install tqdm tabulate python-dateutil pytz nltk regex
uv pip install joblib threadpoolctl pillow pyparsing contourpy cycler fonttools kiwisolver

# Install development tools
echo "🛠️ Installing development tools..."
uv pip install black flake8 pytest pytest-cov jupyter ipykernel

# Install ML models and optimization
echo "🤖 Installing ML models..."
uv pip install xgboost lightgbm catboost optuna

# Install text processing with torch support
echo "📝 Installing text processing..."
uv pip install sentence-transformers

# Test installation
echo "🧪 Testing installation..."
python -c "
import numpy, pandas, sklearn, matplotlib
import black, flake8, pytest
import xgboost, lightgbm, catboost, optuna
print('✅ All packages installed successfully!')
"

echo "🎉 UV setup complete!"
echo ""
echo "To activate the environment:"
echo "  source .venv/bin/activate"
echo ""
echo "To run the codebase:"
echo "  python src/models/compare_models.py"
echo ""
echo "To format code:"
echo "  black src/"
echo ""
echo "To run tests:"
echo "  pytest"
