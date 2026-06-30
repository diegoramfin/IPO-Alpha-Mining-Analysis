# Dead Code Detection Guidelines

## Definition of Dead Code

Dead code refers to code that exists in the codebase but is never executed or used. This includes:

### 1. Unused Functions
Functions that are defined but never called anywhere in the codebase.

**Example - Dead Code:**
```python
def calculate_metrics(data):  # DEAD: Never called anywhere
    return data.mean()

def process_data(data):
    return data * 2

result = process_data(my_data)  # Only process_data is used
```

**Example - Clean Code:**
```python
def process_data(data):
    return data * 2

result = process_data(my_data)
```

### 2. Unused Variables
Variables that are assigned a value but never read or used afterward.

**Example - Dead Code:**
```python
def analyze(data):
    mean_value = data.mean()      # DEAD: Calculated but never used
    std_value = data.std()        # DEAD: Calculated but never used
    max_value = data.max()
    return max_value              # Only max_value is returned/used
```

**Example - Clean Code:**
```python
def analyze(data):
    max_value = data.max()
    return max_value
```

### 3. Unused Imports
Import statements that bring in modules or symbols that are never referenced.

**Example - Dead Code:**
```python
import pandas as pd
import numpy as np          # DEAD: Never used
from datetime import datetime  # DEAD: Never used

df = pd.read_csv("data.csv")
```

**Example - Clean Code:**
```python
import pandas as pd

df = pd.read_csv("data.csv")
```

## Pipeline Awareness

This codebase uses two main pipelines:
- `run_pipeline.sh`
- `run_compare_models.sh`

### Important Distinction

Code that is called by these pipelines is **NOT dead code**, even if it appears unused in isolation.

**Example - NOT Dead Code (Pipeline Entry Point):**
```python
# In train_model.py - called by run_pipeline.sh
def main():
    """Entry point called by run_pipeline.sh"""
    model = train()
    save_model(model)

if __name__ == "__main__":
    main()
```

**Example - Dead Code Within Pipeline File:**
```python
# In train_model.py
def deprecated_training_loop():  # DEAD: Not called by main() or pipeline
    pass

def main():
    model = train()
    save_model(model)
```

## Why Remove Dead Code?

1. **Clarity**: Reduces confusion for developers reading the codebase
2. **Maintainability**: Less code to maintain and update
3. **Performance**: Smaller codebase, faster IDE indexing
4. **Accuracy**: Prevents accidental use of outdated/broken code

## Removed Code Log (Waves 1-5)

The following code was removed during the cleanup and refactoring waves.
Each entry references the work-order that authorized the removal.

### AdaBoost model (WO-004)

- **What**: `AdaBoostClassifier` model configuration and training code.
- **Where**: `src/models/model_factory.py` (model registry), `src/models/pipeline.py`.
- **Why**: Redundant ensemble model that added complexity without performance
  benefit over GradientBoosting.
- **Removed in**: WO-004.

### AdaBoost debug code in pipeline.py (WO-020)

- **What**: Debug/logging statements specific to AdaBoost that remained in
  `src/models/pipeline.py` after the model itself was removed.
- **Where**: `src/models/pipeline.py`.
- **Why**: Dead debug code referencing a model that no longer exists.
- **Removed in**: WO-020.

### TF-IDF text features (WO-016)

- **What**: TF-IDF vectorization features generated from news text.
- **Where**: `src/features/text_features.py`, `src/features/build_dataset.py`.
- **Why**: Replaced by SentenceTransformer embeddings which provide richer
  semantic representation with lower dimensionality and better performance.
- **Removed in**: WO-016.

### K-Means clustering features (WO-016)

- **What**: K-Means cluster assignment features used as additional model
  inputs.
- **Where**: `src/features/build_dataset.py`, `src/features/text_features.py`.
- **Why**: Cluster labels added noise without improving predictive
  performance; embeddings capture semantic structure more effectively.
- **Removed in**: WO-016.

### Temporal novelty features (WO-016)

- **What**: Temporal novelty features measuring how unique a news article was
  relative to recent articles (e.g., time-since-first-seen, decay-weighted
  novelty scores).
- **Where**: `src/features/build_dataset.py`.
- **Why**: Features introduced look-ahead bias and did not improve
  walk-forward validation results.
- **Removed in**: WO-016.

### intraday_gap target leakage (WO-027)

- **What**: `intraday_gap` feature that encoded information from the target
  period, causing target leakage in the training set.
- **Where**: `src/features/build_dataset.py`, feature column in dataset.
- **Why**: The feature used post-event data that was only available at
  prediction time, inflating validation metrics. Removed to establish a
  leakage-free baseline.
- **Removed in**: WO-027.
