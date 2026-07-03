"""
EDA Script 3: Feature Analysis
==============================
Analyze feature characteristics to inform model selection:
- Feature types and distributions
- Dimensionality considerations
- Correlations and multicollinearity
- Feature importance signals

Goal: Understand feature landscape for model selection
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")


def load_data():
    """Load processed dataset."""
    dataset_file = PROCESSED_DIR / "dataset_news_days.csv.gz"
    return pd.read_csv(dataset_file, compression="gzip")


def categorize_features(df):
    """Categorize features by type."""
    feature_groups = {
        "embedding": [c for c in df.columns if c.startswith("emb_")],
        "tfidf": [c for c in df.columns if c.startswith("tfidf_")],
        "cluster": [c for c in df.columns if c.startswith("cluster")],
        "temporal": [c for c in df.columns if c.startswith("temporal_")],
        "technical": [c for c in df.columns if c.startswith("tech_")],
        "sentiment": [c for c in df.columns if "sentiment" in c.lower()],
        "text_features": [c for c in df.columns if c.startswith("tf_")],
        "target": ["r_CO", "r_OC", "r_CC"] if "r_CO" in df.columns else [],
        "identifiers": [
            "symbol",
            "trading_date",
            "date_x",
            "date_y",
            "first_timestamp",
            "last_timestamp",
        ],
    }

    # Find uncategorized
    all_categorized = set()
    for cols in feature_groups.values():
        all_categorized.update(cols)

    feature_groups["other"] = [
        c for c in df.columns if c not in all_categorized
    ]

    return feature_groups


def analyze_feature_groups(df, feature_groups):
    """Analyze each feature group."""
    print("=" * 60)
    print("FEATURE GROUP ANALYSIS")
    print("=" * 60)

    for group_name, cols in feature_groups.items():
        if not cols or group_name in ["identifiers", "target"]:
            continue

        valid_cols = [c for c in cols if c in df.columns]
        if not valid_cols:
            continue

        sub_df = df[valid_cols].select_dtypes(include=[np.number])
        if sub_df.empty:
            continue

        print(f"\n📦 {group_name.upper()} ({len(valid_cols)} features):")
        print(f"   Numeric features: {sub_df.shape[1]}")
        print(f"   Missing values: {sub_df.isnull().sum().sum()}")

        if sub_df.shape[1] > 0:
            # Check for constant features
            constant = (sub_df.std() == 0).sum()
            print(f"   Constant features: {constant}")

            # Check for highly correlated features
            if sub_df.shape[1] > 1 and sub_df.shape[1] < 100:
                corr = sub_df.corr().abs()
                upper = corr.where(
                    np.triu(np.ones(corr.shape), k=1).astype(bool)
                )
                high_corr = (upper > 0.9).sum().sum()
                print(f"   Highly correlated pairs (>0.9): {high_corr}")


def dimensionality_analysis(df, feature_groups):
    """Analyze dimensionality of embedding features."""
    print("\n" + "=" * 60)
    print("DIMENSIONALITY ANALYSIS (Embeddings)")
    print("=" * 60)

    emb_cols = feature_groups.get("embedding", [])
    valid_emb_cols = [c for c in emb_cols if c in df.columns]

    if not valid_emb_cols:
        print("No embedding features found.")
        return

    X = df[valid_emb_cols].dropna()
    print(f"\n📊 Embedding dimensions: {len(valid_emb_cols)}")
    print(f"📊 Samples with valid embeddings: {len(X)}")

    # PCA analysis
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA()
    pca.fit(X_scaled)

    cumvar = np.cumsum(pca.explained_variance_ratio_)

    print("\n📉 PCA Variance Explained:")
    for n_comp, threshold in [
        (10, None),
        (20, None),
        (50, None),
        (None, 0.90),
        (None, 0.95),
        (None, 0.99),
    ]:
        if n_comp:
            var = cumvar[n_comp - 1] if n_comp <= len(cumvar) else cumvar[-1]
            print(f"   {n_comp} components: {var*100:.1f}%")
        else:
            n_for_thresh = np.argmax(cumvar >= threshold) + 1
            print(
                f"   {threshold*100:.0f}% variance: "
                f"{n_for_thresh} components needed"
            )

    # Visualize PCA
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax1 = axes[0]
    ax1.plot(range(1, len(cumvar) + 1), cumvar, "b-", linewidth=2)
    ax1.axhline(y=0.95, color="r", linestyle="--", label="95% variance")
    ax1.axhline(y=0.90, color="orange", linestyle="--", label="90% variance")
    ax1.set_xlabel("Number of Components")
    ax1.set_ylabel("Cumulative Explained Variance")
    ax1.set_title("PCA Explained Variance")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.bar(
        range(1, min(21, len(pca.explained_variance_ratio_) + 1)),
        pca.explained_variance_ratio_[:20],
        edgecolor="black",
        alpha=0.7,
    )
    ax2.set_xlabel("Principal Component")
    ax2.set_ylabel("Variance Ratio")
    ax2.set_title("Individual Variance by Component")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pca_analysis.png", dpi=150, bbox_inches="tight")
    print(f"\n📊 Saved PCA visualization to {OUTPUT_DIR / 'pca_analysis.png'}")
    plt.close()


def feature_importance_preview(df, feature_groups, target="r_CO"):
    """Quick mutual information analysis for feature importance signals."""
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE PREVIEW (Mutual Information)")
    print("=" * 60)

    if target not in df.columns:
        print(f"Target {target} not found.")
        return

    # Select numeric features
    exclude = [
        "symbol",
        "trading_date",
        "date_x",
        "date_y",
        "first_timestamp",
        "last_timestamp",
        "r_CO",
        "r_OC",
        "r_CC",
        "abs_r_CO",
        "r_CO_normalized",
        "abs_r_CO_normalized",
    ]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in exclude]

    # Sample for speed
    sample_df = df.dropna(subset=[target] + feature_cols[:50])
    if len(sample_df) > 1000:
        sample_df = sample_df.sample(1000, random_state=42)

    X = sample_df[feature_cols[:50]]
    y = sample_df[target]

    print(
        f"\n🔍 Computing mutual information for "
        f"{len(feature_cols[:50])} features..."
    )

    mi_scores = mutual_info_regression(X, y, random_state=42)
    mi_df = pd.DataFrame(
        {"feature": feature_cols[:50], "mi_score": mi_scores}
    ).sort_values("mi_score", ascending=False)

    print("\n📈 Top 15 Features by Mutual Information:")
    for i, row in mi_df.head(15).iterrows():
        print(f"   {row['feature']}: {row['mi_score']:.4f}")


def correlation_with_target(df, target="r_CO"):
    """Analyze feature correlations with target."""
    print("\n" + "=" * 60)
    print(f"CORRELATION WITH TARGET ({target})")
    print("=" * 60)

    if target not in df.columns:
        print(f"Target {target} not found.")
        return

    numeric_df = df.select_dtypes(include=[np.number])

    correlations = (
        numeric_df.corr()[target]
        .drop(target)
        .sort_values(key=abs, ascending=False)
    )

    print(f"\n📊 Top 20 Correlations with {target}:")
    for feat, corr in correlations.head(20).items():
        print(f"   {feat}: {corr:+.4f}")

    # Visualize top correlations
    top_features = correlations.head(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["green" if x > 0 else "red" for x in top_features.values]
    ax.barh(
        range(len(top_features)),
        top_features.values,
        color=colors,
        alpha=0.7,
        edgecolor="black",
    )
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features.index)
    ax.set_xlabel("Correlation")
    ax.set_title(f"Top 20 Feature Correlations with {target}")
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / f"correlations_{target}.png", dpi=150, bbox_inches="tight"
    )
    print(
        f"\n📊 Saved correlation plot to "
        f"{OUTPUT_DIR / f'correlations_{target}.png'}"
    )
    plt.close()


def main():
    print("Loading data...")
    df = load_data()

    print(f"Dataset shape: {df.shape}")

    feature_groups = categorize_features(df)

    print("\n📦 Feature Groups Found:")
    for group, cols in feature_groups.items():
        print(f"   {group}: {len(cols)} features")

    analyze_feature_groups(df, feature_groups)
    dimensionality_analysis(df, feature_groups)

    if "r_CO" in df.columns:
        correlation_with_target(df, "r_CO")
        feature_importance_preview(df, feature_groups, "r_CO")

    print("\n✅ Feature analysis complete!")


if __name__ == "__main__":
    main()
