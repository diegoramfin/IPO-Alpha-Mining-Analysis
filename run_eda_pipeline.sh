#!/bin/bash
# EDA Pipeline Script
#
# Runs complete Exploratory Data Analysis pipeline
# Outputs are saved to: eda/outputs/
#   - raw_data_overview.png: Data overview visualizations
#   - target_*.png: Target variable analysis plots
#   - pca_analysis.png: PCA dimensionality analysis
#   - correlations_*.png: Feature correlation plots
#   - gap_predictability_results.txt: Gap analysis metrics
#   - market_memory_analysis.png: Market memory visualizations

echo "========================================"
echo "Running EDA Pipeline"
echo "========================================"
echo ""

# Activate UV environment
if [ -d ".venv" ]; then
    echo "Activating UV environment..."
    source .venv/bin/activate
    echo "✓ UV environment activated"
else
    echo "❌ Error: UV virtual environment not found"
    echo "   Run: ./setup_uv.sh"
    exit 1
fi

# Verify UV environment is active
if [[ "$VIRTUAL_ENV" != "" ]]; then
    echo "✓ Using Python: $(python --version)"
    echo "✓ Environment: $VIRTUAL_ENV"
else
    echo "❌ Error: Virtual environment not activated"
    exit 1
fi
echo ""

# Check if required data exists
echo "Checking data availability..."
RAW_DIR="data/raw"
PROCESSED_DIR="data/processed"

if [ ! -d "$RAW_DIR" ]; then
    echo "❌ Error: Raw data directory not found: $RAW_DIR"
    exit 1
fi

if [ ! -d "$PROCESSED_DIR" ]; then
    echo "❌ Error: Processed data directory not found: $PROCESSED_DIR"
    exit 1
fi

# Check for raw data files
RAW_FILES=$(find "$RAW_DIR" -name "*.tsv" -o -name "*.csv" | wc -l)
if [ "$RAW_FILES" -eq 0 ]; then
    echo "❌ Error: No raw data files found in $RAW_DIR"
    exit 1
fi

# Check for processed dataset
if [ ! -f "$PROCESSED_DIR/dataset_news_days.csv.gz" ]; then
    echo "⚠️  Warning: Processed dataset not found: $PROCESSED_DIR/dataset_news_days.csv.gz"
    echo "   Some EDA scripts may not run properly"
    echo ""
fi

echo "✓ Data directories verified"
echo "✓ Found $RAW_FILES raw data files"
echo ""

# Create outputs directory
OUTPUT_DIR="eda/outputs"
mkdir -p "$OUTPUT_DIR"
echo "✓ Created outputs directory: $OUTPUT_DIR"
echo ""

# Prevent OpenMP threading conflicts
export OMP_NUM_THREADS=1

# Run EDA scripts in sequence
echo "========================================"
echo "Running EDA Scripts"
echo "========================================"
echo ""

# Script 1: Raw Data Exploration
echo "📊 [1/6] Running raw data exploration..."
python eda/01_raw_data_exploration.py
if [ $? -ne 0 ]; then
    echo "❌ Error: Raw data exploration failed"
    exit 1
fi
echo "✓ Raw data exploration completed"
echo ""

# Script 2: Target Variable Analysis
echo "📈 [2/6] Running target variable analysis..."
python eda/02_target_variable_analysis.py
if [ $? -ne 0 ]; then
    echo "❌ Error: Target variable analysis failed"
    exit 1
fi
echo "✓ Target variable analysis completed"
echo ""

# Script 3: Feature Analysis
echo "🔍 [3/6] Running feature analysis..."
python eda/03_feature_analysis.py
if [ $? -ne 0 ]; then
    echo "❌ Error: Feature analysis failed"
    exit 1
fi
echo "✓ Feature analysis completed"
echo ""

# Script 4: Gap Predictability Analysis
echo "🕳️ [4/6] Running gap predictability analysis..."
python eda/04_gap_predictability_analysis.py
if [ $? -ne 0 ]; then
    echo "❌ Error: Gap predictability analysis failed"
    exit 1
fi
echo "✓ Gap predictability analysis completed"
echo ""

# Script 5: Open Assumption Fragility Analysis
echo "💥 [5/6] Running open assumption fragility analysis..."
python eda/05_open_assumption_fragility.py
if [ $? -ne 0 ]; then
    echo "❌ Error: Open assumption fragility analysis failed"
    exit 1
fi
echo "✓ Open assumption fragility analysis completed"
echo ""

# Script 6: Market Memory Analysis
echo "🧠 [6/6] Running market memory analysis..."
python eda/06_market_memory_analysis.py
if [ $? -ne 0 ]; then
    echo "❌ Error: Market memory analysis failed"
    exit 1
fi
echo "✓ Market memory analysis completed"
echo ""

# Summary of outputs
echo "========================================"
echo "EDA Pipeline Completed Successfully!"
echo "========================================"
echo ""
echo "Generated outputs in $OUTPUT_DIR:"
echo ""

# List generated files
if [ -d "$OUTPUT_DIR" ]; then
    echo "📁 Files created:"
    ls -la "$OUTPUT_DIR"/*.png "$OUTPUT_DIR"/*.txt "$OUTPUT_DIR"/*.csv 2>/dev/null | while read line; do
        echo "   $line"
    done
    echo ""
    
    # Count files by type
    PNG_COUNT=$(find "$OUTPUT_DIR" -name "*.png" 2>/dev/null | wc -l)
    TXT_COUNT=$(find "$OUTPUT_DIR" -name "*.txt" 2>/dev/null | wc -l)
    CSV_COUNT=$(find "$OUTPUT_DIR" -name "*.csv" 2>/dev/null | wc -l)
    
    echo "📊 Output summary:"
    echo "   📈 Visualizations (PNG): $PNG_COUNT files"
    echo "   📄 Text reports (TXT): $TXT_COUNT files"
    echo "   📊 Data tables (CSV): $CSV_COUNT files"
    echo ""
else
    echo "⚠️  Warning: No output directory found"
fi

echo "🎉 EDA pipeline completed successfully!"
echo ""
echo "Next steps:"
echo "   1. Review the generated visualizations in $OUTPUT_DIR"
echo "   2. Examine the analysis results and metrics"
echo "   3. Use insights to inform model selection and feature engineering"
echo ""
echo "To run individual EDA scripts:"
echo "   python eda/01_raw_data_exploration.py"
echo "   python eda/02_target_variable_analysis.py"
echo "   ... etc"
