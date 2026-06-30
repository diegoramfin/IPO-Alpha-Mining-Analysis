#!/bin/bash
# Production ML pipeline script - Multi-model training and evaluation
# Requires: UV virtual environment (run setup_uv.sh first)
#
# Outputs are saved to: data/runs/compare/<timestamp>/
#   - run.log: Complete pipeline log
#   - multi_model_comparison.csv: Model comparison results
#   - plots/: Model prediction visualizations

set -e  # Exit on any error

# Function to log with timestamp
log_with_timestamp() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

# Function to handle errors
handle_error() {
    local exit_code=$?
    log_with_timestamp "❌ ERROR: Pipeline failed with exit code $exit_code"
    log_with_timestamp "Check the logs above for details"
    exit $exit_code
}

# Set up error handling
trap handle_error ERR

log_with_timestamp "========================================"
log_with_timestamp "Production ML Pipeline - Multi-Model Training"
log_with_timestamp "========================================"
log_with_timestamp ""

# Check if UV environment exists
if [ ! -d ".venv" ]; then
    log_with_timestamp "❌ Error: UV virtual environment not found"
    log_with_timestamp "   Run: ./setup_uv.sh"
    exit 1
fi

# Activate UV environment
log_with_timestamp "Activating UV environment..."
if ! source .venv/bin/activate; then
    log_with_timestamp "❌ Error: Failed to activate UV environment"
    exit 1
fi

# Verify UV environment is active
if [[ "$VIRTUAL_ENV" == "" ]]; then
    log_with_timestamp "❌ Error: Virtual environment not activated"
    exit 1
fi

log_with_timestamp "✓ UV environment activated"
log_with_timestamp "✓ Using Python: $(python --version)"
log_with_timestamp "✓ Environment: $VIRTUAL_ENV"
log_with_timestamp ""

# Check if required data exists
if [ ! -f "data/processed/dataset_news_days.csv.gz" ]; then
    log_with_timestamp "⚠️  Warning: Dataset not found at data/processed/dataset_news_days.csv.gz"
    log_with_timestamp "   Run: python -m src.features.data_pipeline"
    log_with_timestamp ""
fi

# Run the multi-model training script
log_with_timestamp "Running multi-model training pipeline..."
log_with_timestamp "Outputs will be saved to: data/runs/compare/<timestamp>/"
log_with_timestamp ""

# Prevent OpenMP threading conflicts that cause segfaults with HistGradientBoosting
export OMP_NUM_THREADS=1

# Run with error handling
if python -m src.models.pipeline; then
    log_with_timestamp ""
    log_with_timestamp "========================================"
    log_with_timestamp "✅ Pipeline completed successfully!"
    log_with_timestamp "========================================"
    log_with_timestamp ""
    
    # Find the latest run folder
    LATEST_RUN=$(find data/runs/compare -maxdepth 1 -type d -name "*-*-*_*-*-*" | sort -r | head -1)
    if [ -n "$LATEST_RUN" ]; then
        log_with_timestamp "📁 Results saved to: $LATEST_RUN"
        log_with_timestamp "   - run.log: Complete pipeline log"
        log_with_timestamp "   - multi_model_comparison.csv: Model comparison results"
        log_with_timestamp "   - plots/: Model prediction visualizations"
    else
        log_with_timestamp "📁 Check data/runs/compare/ for the latest run folder"
    fi
else
    handle_error
fi