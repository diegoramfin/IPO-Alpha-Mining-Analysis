"""Dimensionality reduction utilities for feature engineering.

Provides PCA-based dimensionality reduction with proper train/test fitting
to avoid data leakage and improve model performance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


@dataclass
class PCAConfig:
    """Configuration for PCA dimensionality reduction."""

    n_components: int | float | None = 0.90
    apply_to_embeddings: bool = True
    apply_to_all_features: bool = False
    whiten: bool = False
    random_state: int = 42


class FeaturePCAReducer:
    """Apply PCA to reduce feature dimensionality while preserving variance.

    Handles separate PCA for embeddings vs other features to preserve
    interpretability of non-embedding features while reducing
    embedding dimensions.
    """

    def __init__(self, config: PCAConfig | None = None):
        self.config = config or PCAConfig()
        self.embedding_pca: PCA | None = None
        self.all_features_pca: PCA | None = None
        self.embedding_cols: list[str] = []
        self.other_cols: list[str] = []
        self.is_fitted = False

    def fit(
        self, X: pd.DataFrame, feature_names: list[str]
    ) -> FeaturePCAReducer:
        """Fit PCA on training data.

        Args:
            X: Training features DataFrame
            feature_names: List of feature column names to use

        Returns:
            Self for method chaining
        """
        X_subset = X[feature_names].copy()

        # Identify embedding columns
        self.embedding_cols = [
            c for c in feature_names if c.startswith("emb_")
        ]
        self.other_cols = [
            c for c in feature_names if c not in self.embedding_cols
        ]

        logger.info("\n" + "=" * 80)
        logger.info("PCA DIMENSIONALITY REDUCTION")
        logger.info("=" * 80)
        logger.info(f"Total features: {len(feature_names)}")
        logger.info(f"  Embedding features: {len(self.embedding_cols)}")
        logger.info(f"  Other features: {len(self.other_cols)}")

        # Apply PCA to embeddings if requested
        if self.config.apply_to_embeddings and len(self.embedding_cols) > 0:
            logger.info(
                f"\nApplying PCA to {len(self.embedding_cols)} "
                "embedding features..."
            )
            X_emb = X_subset[self.embedding_cols].values

            # Handle NaN/inf values
            if np.any(~np.isfinite(X_emb)):
                logger.warning(
                    "Found non-finite values in embeddings, replacing with 0"
                )
                X_emb = np.nan_to_num(X_emb, nan=0.0, posinf=0.0, neginf=0.0)

            self.embedding_pca = PCA(
                n_components=self.config.n_components,
                whiten=self.config.whiten,
                random_state=self.config.random_state,
            )
            self.embedding_pca.fit(X_emb)

            n_components = self.embedding_pca.n_components_
            explained_var = self.embedding_pca.explained_variance_ratio_.sum()

            logger.info(f"  Original dimensions: {len(self.embedding_cols)}")
            logger.info(f"  Reduced dimensions: {n_components}")
            logger.info(
                f"  Reduction: "
                f"{(1 - n_components/len(self.embedding_cols))*100:.1f}%"
            )
            logger.info(f"  Explained variance: {explained_var*100:.2f}%")

            # Show variance per component
            logger.info("\n  Top 10 components explained variance:")
            for i, var in enumerate(
                self.embedding_pca.explained_variance_ratio_[:10]
            ):
                cumsum = self.embedding_pca.explained_variance_ratio_[
                    : i + 1
                ].sum()
                logger.info(
                    f"    PC{i+1:2d}: {var*100:5.2f}% "
                    f"(cumulative: {cumsum*100:5.2f}%)"
                )

            # Check for low-variance components
            low_var_threshold = 0.01
            low_var_components = np.sum(
                self.embedding_pca.explained_variance_ratio_
                < low_var_threshold
            )
            if low_var_components > 0:
                logger.info(
                    f"\n  Components with <{low_var_threshold*100:.0f}% "
                    f"variance: {low_var_components}"
                )

        # Apply PCA to all features if requested (alternative approach)
        elif self.config.apply_to_all_features:
            logger.info(
                f"\nApplying PCA to all {len(feature_names)} features..."
            )
            X_all = X_subset.values

            # Handle NaN/inf values
            if np.any(~np.isfinite(X_all)):
                logger.warning("Found non-finite values, replacing with 0")
                X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)

            self.all_features_pca = PCA(
                n_components=self.config.n_components,
                whiten=self.config.whiten,
                random_state=self.config.random_state,
            )
            self.all_features_pca.fit(X_all)

            n_components = self.all_features_pca.n_components_
            explained_var = (
                self.all_features_pca.explained_variance_ratio_.sum()
            )

            logger.info(f"  Original dimensions: {len(feature_names)}")
            logger.info(f"  Reduced dimensions: {n_components}")
            logger.info(
                f"  Reduction: "
                f"{(1 - n_components/len(feature_names))*100:.1f}%"
            )
            logger.info(f"  Explained variance: {explained_var*100:.2f}%")

        logger.info("=" * 80 + "\n")
        self.is_fitted = True
        return self

    def transform(
        self, X: pd.DataFrame, feature_names: list[str]
    ) -> pd.DataFrame:
        """Transform features using fitted PCA.

        Args:
            X: Features DataFrame to transform
            feature_names: List of feature column names (must match fit)

        Returns:
            Transformed DataFrame with reduced dimensions
        """
        if not self.is_fitted:
            raise ValueError("PCAReducer must be fitted before transform")

        X_subset = X[feature_names].copy()

        # Transform embeddings
        if self.embedding_pca is not None and len(self.embedding_cols) > 0:
            X_emb = X_subset[self.embedding_cols].values

            # Handle NaN/inf values
            if np.any(~np.isfinite(X_emb)):
                X_emb = np.nan_to_num(X_emb, nan=0.0, posinf=0.0, neginf=0.0)

            X_emb_reduced = self.embedding_pca.transform(X_emb)

            # Create DataFrame with reduced embeddings
            emb_cols = [f"pca_emb_{i}" for i in range(X_emb_reduced.shape[1])]
            X_emb_df = pd.DataFrame(
                X_emb_reduced, columns=emb_cols, index=X.index
            )

            # Combine with other features
            if len(self.other_cols) > 0:
                X_other = X_subset[self.other_cols]
                result = pd.concat([X_other, X_emb_df], axis=1)
            else:
                result = X_emb_df

        # Transform all features
        elif self.all_features_pca is not None:
            X_all = X_subset.values

            # Handle NaN/inf values
            if np.any(~np.isfinite(X_all)):
                X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)

            X_reduced = self.all_features_pca.transform(X_all)

            # Create DataFrame with PCA components
            pca_cols = [f"pca_{i}" for i in range(X_reduced.shape[1])]
            result = pd.DataFrame(X_reduced, columns=pca_cols, index=X.index)

        # No PCA applied
        else:
            result = X_subset

        return result

    def fit_transform(
        self, X: pd.DataFrame, feature_names: list[str]
    ) -> pd.DataFrame:
        """Fit PCA and transform in one step.

        Args:
            X: Training features DataFrame
            feature_names: List of feature column names to use

        Returns:
            Transformed DataFrame with reduced dimensions
        """
        self.fit(X, feature_names)
        return self.transform(X, feature_names)

    def get_feature_names(self, original_features: list[str]) -> list[str]:
        """Get feature names after PCA transformation.

        Args:
            original_features: Original feature names before PCA

        Returns:
            List of feature names after PCA
        """
        if not self.is_fitted:
            return original_features

        if self.embedding_pca is not None:
            # PCA embeddings + other features
            n_pca_components = self.embedding_pca.n_components_
            pca_names = [f"pca_emb_{i}" for i in range(n_pca_components)]
            return self.other_cols + pca_names

        elif self.all_features_pca is not None:
            # All features transformed
            n_pca_components = self.all_features_pca.n_components_
            return [f"pca_{i}" for i in range(n_pca_components)]

        else:
            return original_features

    def get_explained_variance_ratio(self) -> np.ndarray | None:
        """Get explained variance ratio for each component.

        Returns:
            Array of explained variance ratios, or None if PCA not fitted
        """
        if self.embedding_pca is not None:
            return self.embedding_pca.explained_variance_ratio_
        elif self.all_features_pca is not None:
            return self.all_features_pca.explained_variance_ratio_
        return None

    def get_total_explained_variance(self) -> float:
        """Get total explained variance preserved by PCA.

        Returns:
            Total explained variance (0-1), or 1.0 if PCA not applied
        """
        var_ratio = self.get_explained_variance_ratio()
        if var_ratio is not None:
            return var_ratio.sum()
        return 1.0


def analyze_feature_correlations(
    X: pd.DataFrame, feature_names: list[str], threshold: float = 0.9
) -> dict[str, list[tuple[str, str, float]]]:
    """Analyze feature correlations to identify redundant features.

    High correlations suggest PCA could be beneficial.

    Args:
        X: Features DataFrame
        feature_names: List of feature names to analyze
        threshold: Correlation threshold for reporting

    Returns:
        Dictionary with correlation analysis results
    """
    X_subset = X[feature_names].copy()

    # Handle non-finite values
    X_subset = X_subset.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Compute correlation matrix
    corr_matrix = X_subset.corr().abs()

    # Find highly correlated pairs
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if corr_val >= threshold:
                high_corr_pairs.append(
                    (corr_matrix.columns[i], corr_matrix.columns[j], corr_val)
                )

    # Sort by correlation strength
    high_corr_pairs.sort(key=lambda x: x[2], reverse=True)

    # Compute average correlation per feature
    avg_corr = corr_matrix.mean().sort_values(ascending=False)

    logger.info("\n" + "=" * 80)
    logger.info("FEATURE CORRELATION ANALYSIS")
    logger.info("=" * 80)
    logger.info(f"Total features analyzed: {len(feature_names)}")
    logger.info(
        f"High correlation pairs (≥{threshold:.2f}): {len(high_corr_pairs)}"
    )

    if len(high_corr_pairs) > 0:
        logger.info("\nTop 10 highly correlated feature pairs:")
        for feat1, feat2, corr in high_corr_pairs[:10]:
            logger.info(f"  {feat1:30s} <-> {feat2:30s}: {corr:.3f}")
        logger.info(
            "\n  → High correlations suggest PCA could reduce redundancy"
        )
    else:
        logger.info(
            f"\n  → No highly correlated pairs found "
            f"(threshold={threshold:.2f})"
        )

    logger.info("\nFeatures with highest average correlation:")
    for feat, corr in avg_corr.head(10).items():
        logger.info(f"  {feat:40s}: {corr:.3f}")

    logger.info("=" * 80 + "\n")

    return {
        "high_corr_pairs": high_corr_pairs,
        "avg_correlation": avg_corr.to_dict(),
        "corr_matrix": corr_matrix,
    }
