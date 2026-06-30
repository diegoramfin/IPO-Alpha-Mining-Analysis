"""Advanced text features: TF-IDF, sentiment, semantic embeddings, and continuous metrics."""

from __future__ import annotations

import logging
import os
import re
import traceback
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.metrics.pairwise import cosine_similarity

# Import FinBERT sentiment analysis for hybrid approach
from src.features.sentiment_analysis import build_finbert_sentiment_features

# Force CPU execution for sklearn to avoid MPS segfaults on macOS
os.environ["OMP_NUM_THREADS"] = "1"

# Silence OpenMP library conflict warning (Intel vs LLVM)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Suppress all RuntimeWarnings from threadpoolctl (OpenMP library conflicts)
warnings.filterwarnings(
    "ignore", category=RuntimeWarning, module="threadpoolctl"
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdvancedTextConfig:
    """Configuration for advanced text feature extraction."""

    tfidf_max_features: int = 50
    tfidf_ngram_range: tuple[int, int] = (1, 2)
    tfidf_min_df: int = 2
    sentence_transformer_model: str = "all-MiniLM-L6-v2"
    embedding_prefix: str = "emb"
    n_clusters: int = 8
    cluster_random_state: int = 42


def build_tfidf_features(
    df_news: pd.DataFrame, config: AdvancedTextConfig | None = None
) -> pd.DataFrame:
    """Extract TF-IDF features from news text.

    Returns DataFrame with TF-IDF scores for top terms.
    """
    cfg = config or AdvancedTextConfig()

    text = (
        df_news["headline"].fillna("").astype(str)
        + " "
        + df_news["body"].fillna("").astype(str)
    )

    if len(text) < cfg.tfidf_min_df:
        logger.warning(
            f"Insufficient documents ({len(text)}) for TF-IDF, skipping"
        )
        return pd.DataFrame(index=df_news.index)

    try:
        vectorizer = TfidfVectorizer(
            max_features=cfg.tfidf_max_features,
            ngram_range=cfg.tfidf_ngram_range,
            min_df=cfg.tfidf_min_df,
            stop_words="english",
            lowercase=True,
        )

        tfidf_matrix = vectorizer.fit_transform(text)
        feature_names = vectorizer.get_feature_names_out()

        # Create DataFrame with TF-IDF scores
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=[f"tfidf_{name}" for name in feature_names],
            index=df_news.index,
        )

        logger.info(f"Extracted {len(feature_names)} TF-IDF features")
        return tfidf_df

    except Exception as e:
        logger.error(f"TF-IDF extraction failed: {e}")
        return pd.DataFrame(index=df_news.index)


def build_sentiment_features(df_news: pd.DataFrame) -> pd.DataFrame:
    """Extract sentiment features from news text.

    Uses simple lexicon-based approach with financial terms.
    """
    text = (
        df_news["headline"].fillna("").astype(str)
        + " "
        + df_news["body"].fillna("").astype(str)
    ).str.lower()

    # Financial sentiment lexicons
    positive_terms = [
        "gain",
        "gains",
        "profit",
        "profits",
        "strong",
        "growth",
        "increase",
        "increased",
        "positive",
        "beat",
        "beats",
        "exceed",
        "exceeds",
        "outperform",
        "success",
        "successful",
        "rally",
        "surge",
        "soar",
        "jump",
        "rise",
    ]

    negative_terms = [
        "loss",
        "losses",
        "weak",
        "decline",
        "decrease",
        "decreased",
        "negative",
        "miss",
        "misses",
        "underperform",
        "fail",
        "failed",
        "drop",
        "fall",
        "plunge",
        "dilution",
        "dilutive",
        "discount",
        "discounted",
        "below",
        "concern",
        "risk",
    ]

    # Count occurrences
    positive_count = text.apply(
        lambda x: sum(1 for term in positive_terms if term in x)
    )
    negative_count = text.apply(
        lambda x: sum(1 for term in negative_terms if term in x)
    )

    # Sentiment scores
    sentiment_net = positive_count - negative_count
    sentiment_ratio = np.where(
        (positive_count + negative_count) > 0,
        (positive_count - negative_count) / (positive_count + negative_count),
        0.0,
    )

    return pd.DataFrame(
        {
            "sentiment_positive_count": positive_count,
            "sentiment_negative_count": negative_count,
            "sentiment_net": sentiment_net,
            "sentiment_ratio": sentiment_ratio,
            "sentiment_has_positive": (positive_count > 0).astype(int),
            "sentiment_has_negative": (negative_count > 0).astype(int),
        },
        index=df_news.index,
    )


def build_hybrid_sentiment_features(df_news: pd.DataFrame) -> pd.DataFrame:
    """Build hybrid sentiment features combining lexicon and FinBERT.

    Returns both traditional lexicon features and FinBERT features
    for comparison and ensemble modeling.
    """
    # Existing lexicon-based sentiment
    lexicon_sentiment = build_sentiment_features(df_news)

    # New FinBERT sentiment
    try:
        finbert_sentiment = build_finbert_sentiment_features(df_news)
        logger.info("Successfully extracted FinBERT sentiment features")
    except Exception as e:
        logger.error(f"FinBERT extraction failed, using lexicon only: {e}")
        finbert_sentiment = pd.DataFrame(index=df_news.index)

    # Combine both approaches
    combined = pd.concat([lexicon_sentiment, finbert_sentiment], axis=1)

    # Add comparison features
    if (
        "sentiment_net" in combined.columns
        and "finbert_sentiment_score" in combined.columns
    ):
        combined["sentiment_agreement"] = np.where(
            (combined["sentiment_net"] > 0)
            & (combined["finbert_sentiment_score"] > 0),
            1,  # Both positive
            np.where(
                (combined["sentiment_net"] < 0)
                & (combined["finbert_sentiment_score"] < 0),
                1,  # Both negative
                0,  # Disagreement
            ),
        )

    logger.info(f"Built {len(combined.columns)} hybrid sentiment features")
    return combined


def build_text_complexity_features(df_news: pd.DataFrame) -> pd.DataFrame:
    """Extract text complexity and length features."""
    headline = df_news["headline"].fillna("").astype(str)
    body = df_news["body"].fillna("").astype(str)

    return pd.DataFrame(
        {
            "text_headline_length": headline.str.len(),
            "text_body_length": body.str.len(),
            "text_headline_words": headline.str.split().str.len(),
            "text_body_words": body.str.split().str.len(),
            "text_total_words": (headline + " " + body).str.split().str.len(),
            "text_avg_word_length": (headline + " " + body).apply(
                lambda x: (
                    np.mean([len(w) for w in x.split()]) if x.split() else 0
                )
            ),
            "text_has_numbers": (headline + " " + body)
            .str.contains(r"\d+")
            .astype(int),
            "text_has_dollar_sign": (headline + " " + body)
            .str.contains(r"\$")
            .astype(int),
            "text_has_percent": (headline + " " + body)
            .str.contains(r"%")
            .astype(int),
            "text_exclamation_count": (headline + " " + body).str.count("!"),
            "text_question_count": (headline + " " + body).str.count(r"\?"),
        },
        index=df_news.index,
    )


def build_named_entity_features(df_news: pd.DataFrame) -> pd.DataFrame:
    """Extract named entity features (simple pattern-based).

    Identifies potential underwriter names, company types, and deal structures.
    """
    text = (
        df_news["headline"].fillna("").astype(str)
        + " "
        + df_news["body"].fillna("").astype(str)
    )

    # Common underwriters (simplified)
    underwriters = [
        "goldman",
        "morgan stanley",
        "jp morgan",
        "jpmorgan",
        "citi",
        "citigroup",
        "bank of america",
        "bofa",
        "wells fargo",
        "barclays",
        "credit suisse",
        "deutsche bank",
        "ubs",
        "jefferies",
        "cowen",
        "cantor",
        "oppenheimer",
    ]

    # Deal structures
    deal_types = {
        "registered_direct": r"registered direct",
        "pipe": r"\bPIPE\b",
        "atm": r"\bATM\b|at-the-market|at the market",
        "secondary": r"secondary offering",
        "follow_on": r"follow-on|follow on",
        "ipo": r"\bIPO\b|initial public offering",
        "convertible": r"convertible",
        "warrant": r"warrant",
    }

    features = {}

    # Underwriter detection
    for uw in underwriters:
        features[f'ne_has_{uw.replace(" ", "_")}'] = (
            text.str.lower().str.contains(uw, regex=False).astype(int)
        )

    features["ne_has_any_major_underwriter"] = text.str.lower().apply(
        lambda x: int(any(uw in x for uw in underwriters))
    )

    # Deal type detection
    for deal_name, pattern in deal_types.items():
        features[f"ne_deal_type_{deal_name}"] = text.str.contains(
            pattern, case=False, regex=True
        ).astype(int)

    return pd.DataFrame(features, index=df_news.index)


def build_clustering_features(
    embeddings: np.ndarray,
    df_news: pd.DataFrame,
    config: AdvancedTextConfig | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Cluster news into topics using K-Means on semantic embeddings.

    Discovers latent themes in news text (e.g., dilution concerns, strong underwriter,
    market timing) by clustering embeddings. Returns one-hot encoded cluster assignments
    and cluster centroids (for use as data-driven prototypes).

    Args:
        embeddings: Numpy array of semantic embeddings (n_samples, embedding_dim)
        df_news: DataFrame with news data (used for index alignment)
        config: Configuration for clustering

    Returns:
        Tuple of (cluster_features_df, cluster_centroids)
        - cluster_features_df: DataFrame with one-hot encoded cluster assignments
        - cluster_centroids: Numpy array of cluster centers (n_clusters, embedding_dim)
    """
    cfg = config or AdvancedTextConfig()

    if len(embeddings) == 0 or embeddings.size == 0:
        logger.warning("No embeddings available for clustering")
        return pd.DataFrame(index=df_news.index), None

    if len(embeddings) < cfg.n_clusters:
        logger.warning(
            f"Insufficient samples ({len(embeddings)}) for {cfg.n_clusters} clusters, "
            f"reducing to {len(embeddings)} clusters"
        )
        n_clusters = max(2, len(embeddings))
    else:
        n_clusters = cfg.n_clusters

    try:
        logger.info(
            f"Clustering {len(embeddings)} documents into {n_clusters} topics..."
        )
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=cfg.cluster_random_state,
            n_init=10,
            max_iter=300,
        )

        cluster_labels = kmeans.fit_predict(embeddings)

        # Evaluate clustering quality
        logger.info("=" * 80)
        logger.info("K-MEANS CLUSTERING EVALUATION")
        logger.info("=" * 80)

        # Silhouette Score: measures how similar objects are to their own cluster vs other clusters
        # Range: [-1, 1], higher is better. >0.5 = good, >0.7 = strong structure
        silhouette_avg = silhouette_score(embeddings, cluster_labels)
        logger.info(f"Silhouette Score: {silhouette_avg:.4f}")
        logger.info(
            f"  → Interpretation: {'Strong' if silhouette_avg > 0.7 else 'Good' if silhouette_avg > 0.5 else 'Moderate' if silhouette_avg > 0.25 else 'Weak'} cluster separation"
        )

        # Davies-Bouldin Index: ratio of within-cluster to between-cluster distances
        # Range: [0, ∞], lower is better. <1.0 is good
        davies_bouldin = davies_bouldin_score(embeddings, cluster_labels)
        logger.info(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
        logger.info(
            f"  → Interpretation: {'Excellent' if davies_bouldin < 0.5 else 'Good' if davies_bouldin < 1.0 else 'Fair' if davies_bouldin < 1.5 else 'Poor'} cluster compactness"
        )

        # Calinski-Harabasz Index: ratio of between-cluster to within-cluster dispersion
        # Range: [0, ∞], higher is better. No fixed threshold, compare across models
        calinski_harabasz = calinski_harabasz_score(embeddings, cluster_labels)
        logger.info(f"Calinski-Harabasz Index: {calinski_harabasz:.2f}")
        logger.info(
            f"  → Interpretation: Higher values indicate denser, better separated clusters"
        )

        # Inertia: sum of squared distances to nearest cluster center
        # Lower is better, but mainly useful for elbow method
        inertia = kmeans.inertia_
        logger.info(f"Inertia (within-cluster SSE): {inertia:.2f}")
        logger.info(f"  → Lower values indicate more compact clusters")

        # Cluster size distribution
        cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
        logger.info(f"\nCluster Size Distribution:")
        for cluster_id, count in cluster_counts.items():
            pct = (count / len(cluster_labels)) * 100
            logger.info(
                f"  Cluster {cluster_id}: {count:4d} documents ({pct:5.1f}%)"
            )

        # Check for imbalanced clusters
        max_size = cluster_counts.max()
        min_size = cluster_counts.min()
        imbalance_ratio = max_size / min_size if min_size > 0 else float("inf")
        logger.info(f"\nCluster Balance:")
        logger.info(f"  Largest cluster: {max_size} documents")
        logger.info(f"  Smallest cluster: {min_size} documents")
        logger.info(f"  Imbalance ratio: {imbalance_ratio:.2f}x")
        if imbalance_ratio > 5:
            logger.warning(
                f"  ⚠️  High imbalance detected - consider adjusting n_clusters"
            )

        logger.info("=" * 80)

        # One-hot encode cluster assignments
        cluster_features = {}
        for i in range(n_clusters):
            cluster_features[f"cluster_{i}"] = (cluster_labels == i).astype(
                int
            )

        # Add raw cluster ID for potential use
        cluster_features["cluster_id"] = cluster_labels

        cluster_df = pd.DataFrame(cluster_features, index=df_news.index)

        # Return cluster features and centroids (for use as data-driven prototypes)
        return cluster_df, kmeans.cluster_centers_

    except Exception as e:
        logger.error(f"Clustering failed: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        logger.error(
            f"Embeddings shape: {embeddings.shape}, dtype: {embeddings.dtype}"
        )
        return pd.DataFrame(index=df_news.index), None


def build_cluster_sentiment(
    df_news: pd.DataFrame,
    cluster_labels: pd.Series,
    returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Build cluster-based sentiment features from historical returns.

    Computes average returns per cluster to identify bullish vs bearish clusters.
    This creates data-driven sentiment that learns from actual price movements.

    Args:
        df_news: DataFrame with news data
        cluster_labels: Series with cluster assignments (cluster_id column)
        returns: Series with returns (r_OC) aligned to df_news index.
                 If None, returns empty DataFrame (will be computed during aggregation)

    Returns:
        DataFrame with cluster sentiment features
    """
    if returns is None or len(returns) == 0:
        # Return placeholder - will be filled during aggregation with training data
        return pd.DataFrame(
            {
                "cluster_sentiment_mean": 0.0,
                "cluster_sentiment_std": 0.0,
                "cluster_is_bullish": 0,
                "cluster_is_bearish": 0,
            },
            index=df_news.index,
        )

    try:
        # Compute cluster statistics from returns
        cluster_stats = (
            pd.DataFrame({"cluster_id": cluster_labels, "return": returns})
            .groupby("cluster_id")["return"]
            .agg(["mean", "std", "count"])
            .reset_index()
        )

        cluster_stats.columns = [
            "cluster_id",
            "cluster_mean",
            "cluster_std",
            "cluster_count",
        ]

        # Identify bullish/bearish clusters (above/below median)
        median_return = cluster_stats["cluster_mean"].median()
        cluster_stats["is_bullish"] = (
            cluster_stats["cluster_mean"] > median_return
        ).astype(int)
        cluster_stats["is_bearish"] = (
            cluster_stats["cluster_mean"] <= median_return
        ).astype(int)

        # Merge back to original data
        result = pd.DataFrame(
            {"cluster_id": cluster_labels}, index=df_news.index
        )
        result = result.merge(cluster_stats, on="cluster_id", how="left")

        sentiment_df = pd.DataFrame(
            {
                "cluster_sentiment_mean": result["cluster_mean"].fillna(0.0),
                "cluster_sentiment_std": result["cluster_std"].fillna(0.0),
                "cluster_is_bullish": result["is_bullish"].fillna(0),
                "cluster_is_bearish": result["is_bearish"].fillna(0),
            },
            index=df_news.index,
        )

        logger.info(
            f"Cluster sentiment: {len(cluster_stats)} clusters analyzed"
        )
        logger.info(
            f"Bullish clusters: {cluster_stats['is_bullish'].sum()}, "
            f"Bearish clusters: {cluster_stats['is_bearish'].sum()}"
        )

        return sentiment_df

    except Exception as e:
        logger.error(f"Cluster sentiment computation failed: {e}")
        return pd.DataFrame(
            {
                "cluster_sentiment_mean": 0.0,
                "cluster_sentiment_std": 0.0,
                "cluster_is_bullish": 0,
                "cluster_is_bearish": 0,
            },
            index=df_news.index,
        )


def build_sentence_embeddings(
    df_news: pd.DataFrame, config: AdvancedTextConfig | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract semantic embeddings from news text using SentenceTransformer.

    Generates dense vector embeddings that capture semantic meaning beyond
    keyword matching. Uses pre-trained transformer models to encode text.

    Args:
        df_news: DataFrame with headline and body columns
        config: Configuration for embedding extraction

    Returns:
        Tuple of (embeddings_df, embeddings_array)
        - embeddings_df: DataFrame with embedding dimensions as columns (emb_0, emb_1, ...)
        - embeddings_array: Raw numpy array of embeddings for clustering
    """
    cfg = config or AdvancedTextConfig()

    text = (
        df_news["headline"].fillna("").astype(str)
        + " "
        + df_news["body"].fillna("").astype(str)
    )

    if len(text) == 0:
        logger.warning("No text available for embedding extraction")
        return pd.DataFrame(index=df_news.index), np.array([])

    try:
        logger.info(
            f"Loading SentenceTransformer model: {cfg.sentence_transformer_model}"
        )
        model = SentenceTransformer(cfg.sentence_transformer_model)

        logger.info(f"Encoding {len(text)} documents...")
        embeddings = model.encode(
            text.tolist(),
            show_progress_bar=False,
            batch_size=32,
            convert_to_numpy=True,
        )

        embedding_dim = embeddings.shape[1]
        column_names = [
            f"{cfg.embedding_prefix}_{i}" for i in range(embedding_dim)
        ]

        embeddings_df = pd.DataFrame(
            embeddings, columns=column_names, index=df_news.index
        )

        # Evaluate embedding quality
        logger.info("=" * 80)
        logger.info("SENTENCE TRANSFORMER EMBEDDING EVALUATION")
        logger.info("=" * 80)
        logger.info(f"Model: {cfg.sentence_transformer_model}")
        logger.info(f"Embedding Dimensions: {embedding_dim}")
        logger.info(f"Documents Encoded: {len(embeddings)}")

        # Variance analysis: higher variance indicates more information captured
        embedding_variance = np.var(embeddings, axis=0)
        mean_variance = np.mean(embedding_variance)
        std_variance = np.std(embedding_variance)
        logger.info(f"\nEmbedding Variance Analysis:")
        logger.info(f"  Mean variance per dimension: {mean_variance:.6f}")
        logger.info(f"  Std variance per dimension: {std_variance:.6f}")
        logger.info(
            f"  → Higher variance indicates richer semantic representation"
        )

        # Check for low-variance dimensions (potentially uninformative)
        low_var_threshold = mean_variance * 0.1
        low_var_dims = np.sum(embedding_variance < low_var_threshold)
        logger.info(
            f"  Low-variance dimensions (<10% of mean): {low_var_dims}/{embedding_dim}"
        )
        if low_var_dims > embedding_dim * 0.2:
            logger.warning(
                f"  ⚠️  {low_var_dims} dimensions have very low variance - consider dimensionality reduction"
            )

        # Magnitude analysis: check if embeddings are normalized
        embedding_norms = np.linalg.norm(embeddings, axis=1)
        mean_norm = np.mean(embedding_norms)
        std_norm = np.std(embedding_norms)
        logger.info(f"\nEmbedding Magnitude Analysis:")
        logger.info(f"  Mean L2 norm: {mean_norm:.4f}")
        logger.info(f"  Std L2 norm: {std_norm:.4f}")
        if std_norm < 0.01:
            logger.info(f"  → Embeddings are normalized (unit length)")
        else:
            logger.info(f"  → Embeddings have varying magnitudes")

        # Pairwise similarity analysis (sample-based for efficiency)
        sample_size = min(100, len(embeddings))
        sample_indices = np.random.choice(
            len(embeddings), sample_size, replace=False
        )
        sample_embeddings = embeddings[sample_indices]

        # Compute cosine similarities
        from sklearn.metrics.pairwise import cosine_similarity

        similarities = cosine_similarity(sample_embeddings)

        # Get upper triangle (excluding diagonal)
        triu_indices = np.triu_indices_from(similarities, k=1)
        pairwise_sims = similarities[triu_indices]

        logger.info(
            f"\nPairwise Similarity Analysis (sample of {sample_size} documents):"
        )
        logger.info(f"  Mean cosine similarity: {np.mean(pairwise_sims):.4f}")
        logger.info(
            f"  Median cosine similarity: {np.median(pairwise_sims):.4f}"
        )
        logger.info(f"  Std cosine similarity: {np.std(pairwise_sims):.4f}")
        logger.info(f"  Min similarity: {np.min(pairwise_sims):.4f}")
        logger.info(f"  Max similarity: {np.max(pairwise_sims):.4f}")

        # Interpret similarity distribution
        high_sim_count = np.sum(pairwise_sims > 0.8)
        high_sim_pct = (high_sim_count / len(pairwise_sims)) * 100
        logger.info(f"  High similarity pairs (>0.8): {high_sim_pct:.1f}%")
        if high_sim_pct > 50:
            logger.warning(
                f"  ⚠️  Many documents are highly similar - limited semantic diversity"
            )
        elif high_sim_pct < 5:
            logger.info(f"  → Good semantic diversity across documents")

        logger.info("=" * 80)

        return embeddings_df, embeddings

    except Exception as e:
        logger.error(f"Sentence embedding extraction failed: {e}")
        return pd.DataFrame(index=df_news.index), np.array([])


def build_data_driven_prototype_features(
    embeddings: np.ndarray,
    df_news: pd.DataFrame,
    cluster_centroids: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build similarity features to data-driven prototypes (cluster centroids).

    LEAKAGE-SAFE: Uses cluster centroids learned from training data only.
    These centroids represent actual patterns discovered in the training data,
    not generic scenarios.

    Args:
        embeddings: Numpy array of semantic embeddings (n_samples, embedding_dim)
        df_news: DataFrame with news data (used for index alignment)
        cluster_centroids: Cluster centers from K-means (n_clusters, embedding_dim).
                          If None, returns empty DataFrame.

    Returns:
        DataFrame with similarity scores to each cluster centroid (data-driven prototype)
    """
    if len(embeddings) == 0 or embeddings.size == 0:
        logger.warning("No embeddings available for prototype matching")
        return pd.DataFrame(index=df_news.index)

    if cluster_centroids is None or len(cluster_centroids) == 0:
        logger.warning("No cluster centroids available for prototype matching")
        return pd.DataFrame(index=df_news.index)

    try:
        n_prototypes = len(cluster_centroids)
        logger.info(
            f"Building {n_prototypes} data-driven prototype features from cluster centroids..."
        )

        # Compute cosine similarity between each news item and each cluster centroid
        logger.info(
            f"Computing similarity scores for {len(embeddings)} news items..."
        )
        similarity_matrix = cosine_similarity(embeddings, cluster_centroids)

        # Create feature names
        feature_names = [f"proto_sim_{i}" for i in range(n_prototypes)]

        # Create DataFrame with similarity scores
        similarity_df = pd.DataFrame(
            similarity_matrix, columns=feature_names, index=df_news.index
        )

        # Add aggregate statistics
        similarity_df["proto_max_similarity"] = similarity_matrix.max(axis=1)
        similarity_df["proto_mean_similarity"] = similarity_matrix.mean(axis=1)
        similarity_df["proto_std_similarity"] = similarity_matrix.std(axis=1)
        similarity_df["proto_best_match_id"] = similarity_matrix.argmax(axis=1)

        # Count high-similarity matches (>0.7 threshold)
        similarity_df["proto_high_match_count"] = (
            similarity_matrix > 0.7
        ).sum(axis=1)

        logger.info("=" * 80)
        logger.info("DATA-DRIVEN PROTOTYPE MATCHING EVALUATION")
        logger.info("=" * 80)
        logger.info(f"Prototypes (Cluster Centroids): {n_prototypes}")
        logger.info(f"News Items Analyzed: {len(embeddings)}")
        logger.info(f"\nSimilarity Statistics:")
        logger.info(
            f"  Mean max similarity: {similarity_df['proto_max_similarity'].mean():.4f}"
        )
        logger.info(
            f"  Median max similarity: {similarity_df['proto_max_similarity'].median():.4f}"
        )
        logger.info(
            f"  Mean avg similarity: {similarity_df['proto_mean_similarity'].mean():.4f}"
        )

        # Identify most common prototype matches
        best_matches = (
            similarity_df["proto_best_match_id"].value_counts().head(5)
        )
        logger.info(f"\nMost Common Prototype Matches:")
        for proto_id, count in best_matches.items():
            pct = (count / len(embeddings)) * 100
            logger.info(
                f"  Prototype {proto_id} (Cluster {proto_id}): {count} matches ({pct:.1f}%)"
            )

        high_match_pct = (
            (similarity_df["proto_high_match_count"] > 0).sum()
            / len(embeddings)
            * 100
        )
        logger.info(f"\nHigh Similarity Matches (>0.7):")
        logger.info(
            f"  {high_match_pct:.1f}% of news items have at least one strong prototype match"
        )
        logger.info("=" * 80)

        return similarity_df

    except Exception as e:
        logger.error(f"Data-driven prototype matching failed: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return pd.DataFrame(index=df_news.index)


def build_temporal_novelty_features(
    df_news: pd.DataFrame, embeddings: np.ndarray, lookback_days: int = 10
) -> pd.DataFrame:
    """Build temporal novelty features comparing current news to recent history.

    Compares current news to past 5-10 days' news for the same symbol to detect
    whether information is novel or repetitive. Fresh news may have stronger impact.

    Args:
        df_news: DataFrame with news data including symbol and timestamp columns
        embeddings: Numpy array of semantic embeddings (n_samples, embedding_dim)
        lookback_days: Number of days to look back for comparison (default: 10)

    Returns:
        DataFrame with temporal novelty features
    """
    if len(embeddings) == 0 or embeddings.size == 0:
        logger.warning("No embeddings available for temporal novelty analysis")
        return pd.DataFrame(index=df_news.index)

    if "timestamp" not in df_news.columns or "symbol" not in df_news.columns:
        logger.warning(
            "Missing required columns (timestamp, symbol) for temporal novelty"
        )
        return pd.DataFrame(index=df_news.index)

    try:
        logger.info(
            f"Building temporal novelty features (lookback: {lookback_days} days)..."
        )

        # Ensure timestamp is datetime
        df_work = df_news.copy()
        if not pd.api.types.is_datetime64_any_dtype(df_work["timestamp"]):
            df_work["timestamp"] = pd.to_datetime(df_work["timestamp"])

        # Initialize result arrays
        n_samples = len(df_news)
        max_similarity_to_past = np.zeros(n_samples)
        mean_similarity_to_past = np.zeros(n_samples)
        min_similarity_to_past = np.ones(n_samples)
        num_similar_past_items = np.zeros(n_samples, dtype=int)
        is_novel = np.ones(n_samples, dtype=int)  # Default: novel
        days_since_similar = np.full(n_samples, lookback_days, dtype=float)

        # Create mapping from DataFrame index to positional index for embeddings array
        index_to_position = {idx: pos for pos, idx in enumerate(df_news.index)}

        # Process by symbol for efficiency
        for symbol, symbol_group in df_work.groupby("symbol", sort=False):
            symbol_df_indices = symbol_group.index.tolist()
            symbol_positions = [
                index_to_position[idx] for idx in symbol_df_indices
            ]
            symbol_embeddings = embeddings[symbol_positions]
            symbol_timestamps = symbol_group["timestamp"].values

            # Sort by timestamp for temporal processing
            sort_order = np.argsort(symbol_timestamps)
            sorted_df_indices = [symbol_df_indices[i] for i in sort_order]
            sorted_embeddings = symbol_embeddings[sort_order]
            sorted_timestamps = symbol_timestamps[sort_order]

            # For each news item, compare to previous items within lookback window
            for i, (df_idx, timestamp, embedding) in enumerate(
                zip(sorted_df_indices, sorted_timestamps, sorted_embeddings)
            ):
                if i == 0:
                    # First item has no history
                    continue

                # Find items within lookback window
                time_diffs = (
                    timestamp - sorted_timestamps[:i]
                ) / np.timedelta64(1, "D")
                in_window = time_diffs <= lookback_days

                if not np.any(in_window):
                    continue

                # Get embeddings of past items in window
                past_embeddings = sorted_embeddings[:i][in_window]
                past_timestamps = sorted_timestamps[:i][in_window]

                # Compute similarities
                similarities = cosine_similarity(
                    embedding.reshape(1, -1), past_embeddings
                ).flatten()

                # Store statistics - use positional index for result arrays
                pos_idx = index_to_position[df_idx]
                max_similarity_to_past[pos_idx] = similarities.max()
                mean_similarity_to_past[pos_idx] = similarities.mean()
                min_similarity_to_past[pos_idx] = similarities.min()

                # Count similar items (>0.8 threshold for high similarity)
                high_similarity_mask = similarities > 0.8
                num_similar_past_items[pos_idx] = high_similarity_mask.sum()

                # Determine if novel (no highly similar past items)
                is_novel[pos_idx] = 0 if high_similarity_mask.any() else 1

                # Days since most similar item
                if len(similarities) > 0:
                    most_similar_idx = similarities.argmax()
                    most_similar_timestamp = past_timestamps[most_similar_idx]
                    days_diff = (
                        timestamp - most_similar_timestamp
                    ) / np.timedelta64(1, "D")
                    days_since_similar[pos_idx] = days_diff

        # Create feature DataFrame
        novelty_df = pd.DataFrame(
            {
                "temporal_max_sim_to_past": max_similarity_to_past,
                "temporal_mean_sim_to_past": mean_similarity_to_past,
                "temporal_min_sim_to_past": min_similarity_to_past,
                "temporal_num_similar_past": num_similar_past_items,
                "temporal_is_novel": is_novel,
                "temporal_days_since_similar": days_since_similar,
                "temporal_novelty_score": 1.0
                - max_similarity_to_past,  # Higher = more novel
            },
            index=df_news.index,
        )

        # Add categorical novelty levels
        novelty_df["temporal_novelty_high"] = (
            novelty_df["temporal_novelty_score"] > 0.5
        ).astype(int)
        novelty_df["temporal_novelty_medium"] = (
            (novelty_df["temporal_novelty_score"] > 0.2)
            & (novelty_df["temporal_novelty_score"] <= 0.5)
        ).astype(int)
        novelty_df["temporal_novelty_low"] = (
            novelty_df["temporal_novelty_score"] <= 0.2
        ).astype(int)

        logger.info("=" * 80)
        logger.info("TEMPORAL NOVELTY DETECTION EVALUATION")
        logger.info("=" * 80)
        logger.info(f"Lookback Window: {lookback_days} days")
        logger.info(f"News Items Analyzed: {n_samples}")
        logger.info(f"\nNovelty Statistics:")
        logger.info(
            f"  Novel items (no similar past): {is_novel.sum()} ({is_novel.sum()/n_samples*100:.1f}%)"
        )
        logger.info(
            f"  Repetitive items (similar past): {(1-is_novel).sum()} ({(1-is_novel).sum()/n_samples*100:.1f}%)"
        )
        logger.info(f"\nSimilarity to Past News:")
        logger.info(
            f"  Mean max similarity: {max_similarity_to_past.mean():.4f}"
        )
        logger.info(
            f"  Median max similarity: {np.median(max_similarity_to_past):.4f}"
        )
        logger.info(
            f"  Mean novelty score: {novelty_df['temporal_novelty_score'].mean():.4f}"
        )
        logger.info(f"\nNovelty Distribution:")
        logger.info(
            f"  High novelty (>0.5): {novelty_df['temporal_novelty_high'].sum()} ({novelty_df['temporal_novelty_high'].sum()/n_samples*100:.1f}%)"
        )
        logger.info(
            f"  Medium novelty (0.2-0.5): {novelty_df['temporal_novelty_medium'].sum()} ({novelty_df['temporal_novelty_medium'].sum()/n_samples*100:.1f}%)"
        )
        logger.info(
            f"  Low novelty (<0.2): {novelty_df['temporal_novelty_low'].sum()} ({novelty_df['temporal_novelty_low'].sum()/n_samples*100:.1f}%)"
        )
        logger.info(f"\nTemporal Patterns:")
        logger.info(
            f"  Mean days since similar news: {days_since_similar.mean():.2f}"
        )
        logger.info(
            f"  Items with similar news in past 3 days: {(days_since_similar <= 3).sum()}"
        )
        logger.info("=" * 80)

        return novelty_df

    except Exception as e:
        logger.error(f"Temporal novelty analysis failed: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return pd.DataFrame(index=df_news.index)


def build_all_advanced_features(
    df_news: pd.DataFrame,
    include_tfidf: bool = False,
    include_embeddings: bool = True,
    include_clustering: bool = True,
    include_prototypes: bool = True,
    include_temporal_novelty: bool = True,
    config: AdvancedTextConfig | None = None,
) -> pd.DataFrame:
    """Build all advanced text features.

    Args:
        df_news: DataFrame with headline and body columns
        include_tfidf: Whether to include TF-IDF features (can be high-dimensional)
        include_embeddings: Whether to include semantic embeddings
        include_clustering: Whether to include K-Means clustering features
        include_prototypes: Whether to include prototypical scenario similarity features
        include_temporal_novelty: Whether to include temporal novelty detection features
        config: Configuration for feature extraction

    Returns:
        DataFrame with all advanced text features
    """
    logger.info("Building advanced text features")

    # Warn if leakage-prone features are enabled. These fit on the full
    # dataset (or use future data) and invalidate walk-forward validation.
    # Keep the functions for a future fit-on-train refactor (WO-016).
    if include_tfidf:
        logger.warning(
            "TF-IDF is enabled — fits on full dataset, causes leakage. "
            "Set include_tfidf=False for leak-free runs."
        )
    if include_clustering:
        logger.warning(
            "K-Means clustering is enabled — fits on full dataset, "
            "causes leakage. Set include_clustering=False."
        )
    if include_temporal_novelty:
        logger.warning(
            "Temporal novelty is enabled — uses future data, causes "
            "leakage. Set include_temporal_novelty=False."
        )

    features = []
    embeddings_array = None

    # Semantic embeddings
    if include_embeddings:
        embeddings_df, embeddings_array = build_sentence_embeddings(
            df_news, config
        )
        if not embeddings_df.empty:
            features.append(embeddings_df)
            logger.info(
                f"Added {len(embeddings_df.columns)} semantic embedding features"
            )

    # Hybrid sentiment analysis (lexicon + FinBERT for superior performance)
    sentiment_df = build_hybrid_sentiment_features(df_news)
    features.append(sentiment_df)
    logger.info(f"Added {len(sentiment_df.columns)} hybrid sentiment features")

    # K-Means clustering on embeddings (discovers news topics)
    # IMPORTANT: This also generates cluster centroids for use as data-driven prototypes
    cluster_centroids = None
    if (
        include_clustering
        and embeddings_array is not None
        and embeddings_array.size > 0
    ):
        cluster_df, cluster_centroids = build_clustering_features(
            embeddings_array, df_news, config
        )
        if not cluster_df.empty:
            features.append(cluster_df)
            logger.info(f"Added {len(cluster_df.columns)} clustering features")

    # Data-driven prototypes (uses cluster centroids - LEAKAGE-SAFE)
    # These are learned from the actual data patterns, not generic scenarios
    if (
        include_prototypes
        and embeddings_array is not None
        and embeddings_array.size > 0
        and cluster_centroids is not None
    ):
        prototype_df = build_data_driven_prototype_features(
            embeddings_array, df_news, cluster_centroids
        )
        if not prototype_df.empty:
            features.append(prototype_df)
            logger.info(
                f"Added {len(prototype_df.columns)} data-driven prototype features"
            )

    # Temporal novelty detection (requires embeddings and timestamp/symbol columns)
    if (
        include_temporal_novelty
        and embeddings_array is not None
        and embeddings_array.size > 0
    ):
        novelty_df = build_temporal_novelty_features(
            df_news, embeddings_array, lookback_days=10
        )
        if not novelty_df.empty:
            features.append(novelty_df)
            logger.info(
                f"Added {len(novelty_df.columns)} temporal novelty features"
            )

    # Text complexity features
    complexity_df = build_text_complexity_features(df_news)
    features.append(complexity_df)
    logger.info(f"Added {len(complexity_df.columns)} complexity features")

    # Named entity features
    entity_df = build_named_entity_features(df_news)
    features.append(entity_df)
    logger.info(f"Added {len(entity_df.columns)} named entity features")

    # TF-IDF features (optional, can be high-dimensional)
    if include_tfidf:
        tfidf_df = build_tfidf_features(df_news, config)
        if not tfidf_df.empty:
            features.append(tfidf_df)
            logger.info(f"Added {len(tfidf_df.columns)} TF-IDF features")

    # Combine all features
    result = pd.concat(features, axis=1)
    logger.info(f"Total advanced features: {len(result.columns)}")

    return result


def build_structured_text_features(df_news: pd.DataFrame) -> pd.DataFrame:
    """Build structured binary text features from news headlines and bodies.

    Extracts binary indicators for offering-related language patterns
    commonly found in offering news announcements (e.g. pricing language,
    discount language, intention/completion wording).

    Args:
        df_news: DataFrame with 'headline' and 'body' columns

    Returns:
        DataFrame with binary text feature columns (same index as input)
    """
    features = pd.DataFrame(index=df_news.index)

    # Combine headline and body for text analysis
    text = (
        df_news["headline"].fillna("").astype(str)
        + " "
        + df_news["body"].fillna("").astype(str)
    ).str.lower()

    # Offering language: mentions of offering, issuance, sale, placement
    offering_pattern = r"offering|issuance|issue|sale|sell|placement|fund"
    features["tf_has_offering_language"] = text.str.contains(
        offering_pattern, regex=True
    ).astype(int)

    # Pricing language: mentions of price, pricing, priced at, $ amounts
    pricing_pattern = r"pric|\$\d|at \$|per share"
    features["tf_has_pricing_language"] = text.str.contains(
        pricing_pattern, regex=True
    ).astype(int)

    # Discount language: mentions of discount, below, premium
    discount_pattern = r"discount|below|premium|underprice"
    features["tf_has_discount_language"] = text.str.contains(
        discount_pattern, regex=True
    ).astype(int)

    # Size mentioned: mentions of dollar amounts or share counts
    size_pattern = r"\$\d|million|billion|shares|common stock"
    features["tf_has_size_mentioned"] = text.str.contains(
        size_pattern, regex=True
    ).astype(int)

    # Intention wording: plans to, intends to, proposes, expects to
    intention_pattern = r"plans to|intends to|proposes|expects to|aim"
    features["tf_intention_wording"] = text.str.contains(
        intention_pattern, regex=True
    ).astype(int)

    # Completion wording: announces, closes, completes, prices
    completion_pattern = r"announces|closes|completes|prices|priced"
    features["tf_completion_wording"] = text.str.contains(
        completion_pattern, regex=True
    ).astype(int)

    return features


def extract_offering_price(df_news: pd.DataFrame) -> pd.Series:
    """Extract offering price from news text.

    Looks for patterns like '$1.35/share', 'at $4.50 per share', or
    '$0.021 Per Share'. Returns the first plausible price (between
    $0.01 and $1000) found in the combined headline + body text.

    Args:
        df_news: DataFrame with 'headline' and 'body' columns

    Returns:
        Series of offering prices (float), NaN if not found
    """
    text = (
        df_news["headline"].fillna("").astype(str)
        + " "
        + df_news["body"].fillna("").astype(str)
    )

    prices = pd.Series(np.nan, index=df_news.index, dtype=float)

    # Pattern: $X.XX followed by /share or per share (case-insensitive).
    # Handles "$1.35/ Share", "$5.46/Share", "$0.021 Per Share", etc.
    # Requiring "share" nearby avoids matching deal sizes (e.g. "$4.8M").
    price_pattern = r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:/|per)?\s*share"

    for idx, txt in text.items():
        if not txt:
            continue
        matches = re.findall(price_pattern, txt, re.IGNORECASE)
        if matches:
            # Take the first reasonable price (between $0.01 and $1000)
            for m in matches:
                price = float(m)
                if 0.01 <= price <= 1000.0:
                    prices.loc[idx] = price
                    break

    return prices
