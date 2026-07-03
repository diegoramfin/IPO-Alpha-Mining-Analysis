"""
EDA Script 4: Gap (r_CO) Analysis
=================================
Analyze the overnight gap and its relationship with other features.

NOTE: This analysis is now primarily exploratory since we use POST-MARKET OPEN
prediction. We KNOW r_CO at prediction time, so we don't need to predict it.

This file is retained for:
  1. Understanding gap dynamics and correlations
  2. Historical analysis of gap patterns
  3. Validating that r_CO is a useful feature for predicting r_OC
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """Load the processed dataset."""
    dataset_file = PROCESSED_DIR / "dataset_news_days.csv.gz"
    if dataset_file.exists():
        df = pd.read_csv(dataset_file, compression="gzip")
        print(f"Loaded {len(df):,} rows from {dataset_file.name}")
        return df
    else:
        raise FileNotFoundError(f"Dataset not found: {dataset_file}")


def get_preopen_features(df: pd.DataFrame) -> list[str]:
    """Get features available before open (for historical analysis only).

    NOTE: With POST-MARKET OPEN prediction, we now know r_CO and open price.
    This function is kept for historical gap dynamics analysis.
    """

    # Core pre-open features
    core_features = [
        "vol20_cc",
        "offering_discount",
        "abs_offering_discount",
        "has_offering_price",
        "offering_discount_category",
        "offering_size_millions",
        "has_offering_size",
        "offering_discount_vol_normalized",
        "abs_discount_vol_normalized",
        "discount_size_interaction",
        "discount_vs_momentum",
        "offering_near_low20d",
        "offering_discount_delta",
        "offering_discount_quantile",
        "offering_discount_mkt_quantile",
        "offering_discount_hurst",
    ]

    # Technical features (all use prior day data)
    technical_features = [
        "tech_vol5",
        "tech_vol10",
        "tech_vol_of_vol",
        "tech_ret5d",
        "tech_ret10d",
        "tech_ret20d",
        "tech_trend_strength",
        "tech_pct_from_high20d",
        "tech_pct_from_low20d",
        "tech_at_high20d",
        "tech_at_low20d",
        "tech_pct_from_high60d",
        "tech_pct_from_low60d",
        "tech_gap",
        "tech_gap_up",
        "tech_gap_down",
        "tech_rel_volume5d",
        "tech_rel_volume20d",
    ]

    explicit = core_features + technical_features

    # Pattern-matched features
    pattern_features = []
    pattern_features.extend([c for c in df.columns if c.startswith("tf_")])
    pattern_features.extend(
        [c for c in df.columns if c.startswith("sentiment_")]
    )
    pattern_features.extend([c for c in df.columns if c.startswith("text_")])
    pattern_features.extend([c for c in df.columns if c.startswith("ne_has_")])
    pattern_features.extend(
        [c for c in df.columns if c.startswith("ne_deal_type_")]
    )
    pattern_features.extend([c for c in df.columns if c.startswith("emb_")])
    pattern_features.extend(
        [c for c in df.columns if c.startswith("cluster_")]
    )
    pattern_features.extend([c for c in df.columns if c.startswith("tfidf_")])
    pattern_features.extend([c for c in df.columns if c.startswith("proto_")])
    pattern_features.extend(
        [c for c in df.columns if c.startswith("temporal_")]
    )

    all_features = explicit + pattern_features
    available = [c for c in all_features if c in df.columns]
    return list(dict.fromkeys(available))  # Remove duplicates


def time_split(df: pd.DataFrame):
    """Strict time-based split."""
    df = df.copy()
    if "year" not in df.columns:
        df["year"] = pd.to_datetime(df["trading_date"]).dt.year

    train = df[df["year"].isin([2021, 2022])].copy()
    val = df[df["year"] == 2023].copy()
    test = df[df["year"] == 2024].copy()
    return train, val, test


def evaluate_predictions(y_true, y_pred, name=""):
    """Calculate comprehensive metrics."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_t = y_true[mask]
    y_p = y_pred[mask]

    r2 = r2_score(y_t, y_p)
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    mae = mean_absolute_error(y_t, y_p)

    # Directional accuracy
    dir_acc = np.mean(np.sign(y_t) == np.sign(y_p))

    # Correlation
    corr = np.corrcoef(y_t, y_p)[0, 1]

    return {
        "name": name,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "directional_accuracy": dir_acc,
        "correlation": corr,
        "n_samples": len(y_t),
    }


def print_metrics(metrics: dict):
    """Pretty print metrics."""
    print(f"\n  {'Metric':<25} {'Value':>12}")
    print(f"  {'-'*37}")
    print(f"  {'R²':<25} {metrics['r2']:>12.4f}")
    print(f"  {'RMSE':<25} {metrics['rmse']:>12.4f}")
    print(f"  {'MAE':<25} {metrics['mae']:>12.4f}")
    print(
        f"  {'Directional Accuracy':<25} "
        f"{metrics['directional_accuracy']:>12.1%}"
    )
    print(f"  {'Correlation':<25} {metrics['correlation']:>12.4f}")
    print(f"  {'N samples':<25} {metrics['n_samples']:>12,}")


def run_analysis():
    """Main analysis: how predictable is r_CO from pre-open features?"""

    print("=" * 70)
    print("GAP (r_CO) PREDICTABILITY ANALYSIS")
    print("=" * 70)

    # Load data
    df = load_data()

    # Check for target
    if "r_CO" not in df.columns:
        raise ValueError("r_CO column not found in dataset")

    print("\n📊 Target: r_CO (overnight gap = log(open / close_prev))")
    print(f"   Mean: {df['r_CO'].mean():.4f}")
    print(f"   Std:  {df['r_CO'].std():.4f}")
    print(f"   Min:  {df['r_CO'].min():.4f}")
    print(f"   Max:  {df['r_CO'].max():.4f}")

    # Get features
    features = get_preopen_features(df)
    print(f"\n📋 Using {len(features)} pre-open features")

    # Count feature types
    n_emb = len([f for f in features if f.startswith("emb_")])
    n_tf = len([f for f in features if f.startswith("tf_")])
    n_sentiment = len([f for f in features if f.startswith("sentiment_")])
    n_tech = len([f for f in features if f.startswith("tech_")])
    n_offering = len(
        [f for f in features if "offering" in f or "discount" in f]
    )
    print(
        f"   Embeddings: {n_emb}, Text flags: {n_tf}, Sentiment: {n_sentiment}"
    )
    print(f"   Technical: {n_tech}, Offering-related: {n_offering}")

    # Split data
    train, val, test = time_split(df)
    print("\n📅 Data splits:")
    print(f"   Train (2021-2022): {len(train):,} samples")
    print(f"   Val (2023):        {len(val):,} samples")
    print(f"   Test (2024):       {len(test):,} samples")

    # Prepare data
    X_train = train[features].copy()
    y_train = train["r_CO"].copy()
    X_val = val[features].copy()
    y_val = val["r_CO"].copy()
    X_test = test[features].copy()
    y_test = test["r_CO"].copy()

    # Fill NaN and Inf for modeling
    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_val = X_val.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Drop rows with NaN target
    train_mask = ~y_train.isna()
    val_mask = ~y_val.isna()
    test_mask = ~y_test.isna()

    X_train, y_train = X_train[train_mask], y_train[train_mask]
    X_val, y_val = X_val[val_mask], y_val[val_mask]
    X_test, y_test = X_test[test_mask], y_test[test_mask]

    print("\n   After removing NaN targets:")
    print(
        f"   Train: {len(X_train):,}, Val: {len(X_val):,}, "
        f"Test: {len(X_test):,}"
    )

    # =========================================================================
    # Model 1: ElasticNet (simple linear baseline)
    # =========================================================================
    print("\n" + "=" * 70)
    print("MODEL 1: ElasticNet (Linear)")
    print("=" * 70)

    enet = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)),
        ]
    )
    enet.fit(X_train, y_train)

    pred_train = enet.predict(X_train)
    pred_val = enet.predict(X_val)
    pred_test = enet.predict(X_test)

    print("\n📈 Training Set:")
    print_metrics(evaluate_predictions(y_train.values, pred_train, "train"))

    print("\n📈 Validation Set (2023):")
    print_metrics(evaluate_predictions(y_val.values, pred_val, "val"))

    print("\n📈 Test Set (2024):")
    enet_test_metrics = evaluate_predictions(y_test.values, pred_test, "test")
    print_metrics(enet_test_metrics)

    # =========================================================================
    # Model 2: Gradient Boosting (nonlinear)
    # =========================================================================
    print("\n" + "=" * 70)
    print("MODEL 2: Gradient Boosting (Nonlinear)")
    print("=" * 70)

    gb = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    random_state=42,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                ),
            ),
        ]
    )
    gb.fit(X_train, y_train)

    pred_train_gb = gb.predict(X_train)
    pred_val_gb = gb.predict(X_val)
    pred_test_gb = gb.predict(X_test)

    print("\n📈 Training Set:")
    print_metrics(evaluate_predictions(y_train.values, pred_train_gb, "train"))

    print("\n📈 Validation Set (2023):")
    print_metrics(evaluate_predictions(y_val.values, pred_val_gb, "val"))

    print("\n📈 Test Set (2024):")
    gb_test_metrics = evaluate_predictions(y_test.values, pred_test_gb, "test")
    print_metrics(gb_test_metrics)

    # =========================================================================
    # Feature importance (top features for gap prediction)
    # =========================================================================
    print("\n" + "=" * 70)
    print("TOP FEATURES FOR GAP PREDICTION (Gradient Boosting)")
    print("=" * 70)

    importances = gb.named_steps["model"].feature_importances_
    feature_importance = pd.DataFrame(
        {"feature": features, "importance": importances}
    ).sort_values("importance", ascending=False)

    print("\nTop 20 features:")
    for i, row in feature_importance.head(20).iterrows():
        print(f"  {row['importance']:.4f}  {row['feature']}")

    # =========================================================================
    # Baseline comparison
    # =========================================================================
    print("\n" + "=" * 70)
    print("BASELINE COMPARISON")
    print("=" * 70)

    # Naive baseline: predict mean
    naive_pred = np.full_like(y_test.values, y_train.mean())
    naive_metrics = evaluate_predictions(
        y_test.values, naive_pred, "naive_mean"
    )

    print("\n📊 Naive Baseline (predict training mean):")
    print_metrics(naive_metrics)

    # =========================================================================
    # Summary Results
    # =========================================================================
    print("\n" + "=" * 70)
    print("GAP PREDICTABILITY RESULTS")
    print("=" * 70)

    print(
        f"""
    Gap (r_CO) Predictability Results (Test Set - 2024):

    ┌─────────────────────┬──────────┬───────────┬──────────────┐
    │ Model               │    R²    │   Corr    │  Dir. Acc.   │
    ├─────────────────────┼──────────┼───────────┼──────────────┤
    """
        f"    │ Naive (mean)        │ "
        f"{naive_metrics['r2']:>8.4f} │ "
        f"{naive_metrics['correlation']:>9.4f} │ "
        f"{naive_metrics['directional_accuracy']:>11.1%} │\n"
        f"    │ ElasticNet          │ "
        f"{enet_test_metrics['r2']:>8.4f} │ "
        f"{enet_test_metrics['correlation']:>9.4f} │ "
        f"{enet_test_metrics['directional_accuracy']:>11.1%} │\n"
        f"    │ Gradient Boosting   │ "
        f"{gb_test_metrics['r2']:>8.4f} │ "
        f"{gb_test_metrics['correlation']:>9.4f} │ "
        f"{gb_test_metrics['directional_accuracy']:>11.1%} │\n"
        f"""
    └─────────────────────┴──────────┴───────────┴──────────────┘
    """
    )

    # Key metrics for reference
    print("\n📊 Key Metrics:")
    print(f"   Gradient Boosting R²: {gb_test_metrics['r2']:.4f}")
    print(
        f"   Gradient Boosting Correlation: "
        f"{gb_test_metrics['correlation']:.4f}"
    )
    print(
        f"   Gradient Boosting Directional Accuracy: "
        f"{gb_test_metrics['directional_accuracy']:.1%}"
    )

    return {
        "enet": enet_test_metrics,
        "gb": gb_test_metrics,
        "naive": naive_metrics,
        "feature_importance": feature_importance,
    }


if __name__ == "__main__":
    results = run_analysis()
