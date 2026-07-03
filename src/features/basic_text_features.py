"""Advanced text features: sentiment, embeddings, and metrics."""

from __future__ import annotations

import logging
import os
import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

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

    sentence_transformer_model: str = "all-MiniLM-L6-v2"
    embedding_prefix: str = "emb"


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
        - embeddings_df: DataFrame with embedding dimensions
          as columns (emb_0, emb_1, ...)
        - embeddings_array: Raw numpy array of embeddings
          for clustering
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
            "Loading SentenceTransformer model: %s",
            cfg.sentence_transformer_model,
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
        logger.info("Model: %s", cfg.sentence_transformer_model)
        logger.info("Embedding Dimensions: %d", embedding_dim)
        logger.info("Documents Encoded: %d", len(embeddings))

        # Variance analysis: higher variance indicates more
        # information captured
        embedding_variance = np.var(embeddings, axis=0)
        mean_variance = np.mean(embedding_variance)
        std_variance = np.std(embedding_variance)
        logger.info("\nEmbedding Variance Analysis:")
        logger.info("  Mean variance per dimension: %f", mean_variance)
        logger.info("  Std variance per dimension: %f", std_variance)
        logger.info(
            "  -> Higher variance indicates richer semantic" " representation"
        )

        # Check for low-variance dimensions (potentially
        # uninformative)
        low_var_threshold = mean_variance * 0.1
        low_var_dims = np.sum(embedding_variance < low_var_threshold)
        logger.info(
            "  Low-variance dimensions (<10%% of mean):" " %d/%d",
            low_var_dims,
            embedding_dim,
        )
        if low_var_dims > embedding_dim * 0.2:
            logger.warning(
                "  %d dimensions have very low variance"
                " - consider dimensionality reduction",
                low_var_dims,
            )

        # Magnitude analysis: check if embeddings are
        # normalized
        embedding_norms = np.linalg.norm(embeddings, axis=1)
        mean_norm = np.mean(embedding_norms)
        std_norm = np.std(embedding_norms)
        logger.info("\nEmbedding Magnitude Analysis:")
        logger.info("  Mean L2 norm: %.4f", mean_norm)
        logger.info("  Std L2 norm: %.4f", std_norm)
        if std_norm < 0.01:
            logger.info("  -> Embeddings are normalized" " (unit length)")
        else:
            logger.info("  -> Embeddings have varying" " magnitudes")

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
            "\nPairwise Similarity Analysis (sample of" " %d documents):",
            sample_size,
        )
        logger.info("  Mean cosine similarity: %.4f", np.mean(pairwise_sims))
        logger.info(
            "  Median cosine similarity: %.4f", np.median(pairwise_sims)
        )
        logger.info("  Std cosine similarity: %.4f", np.std(pairwise_sims))
        logger.info("  Min similarity: %.4f", np.min(pairwise_sims))
        logger.info("  Max similarity: %.4f", np.max(pairwise_sims))

        # Interpret similarity distribution
        high_sim_count = np.sum(pairwise_sims > 0.8)
        high_sim_pct = (high_sim_count / len(pairwise_sims)) * 100
        logger.info("  High similarity pairs (>0.8): %.1f%%", high_sim_pct)
        if high_sim_pct > 50:
            logger.warning(
                "  Many documents are highly similar"
                " - limited semantic diversity"
            )
        elif high_sim_pct < 5:
            logger.info("  -> Good semantic diversity across documents")

        logger.info("=" * 80)

        return embeddings_df, embeddings

    except Exception as e:
        logger.error(f"Sentence embedding extraction failed: {e}")
        return pd.DataFrame(index=df_news.index), np.array([])


def build_all_advanced_features(
    df_news: pd.DataFrame,
    include_embeddings: bool = True,
    config: AdvancedTextConfig | None = None,
) -> pd.DataFrame:
    """Build all advanced text features.

    Args:
        df_news: DataFrame with headline and body columns
        include_embeddings: Whether to include semantic embeddings
        config: Configuration for feature extraction

    Returns:
        DataFrame with all advanced text features
    """
    logger.info("Building advanced text features")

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
                "Added %d semantic embedding features",
                len(embeddings_df.columns),
            )

    # Hybrid sentiment analysis (lexicon + FinBERT for superior performance)
    sentiment_df = build_hybrid_sentiment_features(df_news)
    features.append(sentiment_df)
    logger.info(f"Added {len(sentiment_df.columns)} hybrid sentiment features")

    # Text complexity features
    complexity_df = build_text_complexity_features(df_news)
    features.append(complexity_df)
    logger.info(f"Added {len(complexity_df.columns)} complexity features")

    # Named entity features
    entity_df = build_named_entity_features(df_news)
    features.append(entity_df)
    logger.info(f"Added {len(entity_df.columns)} named entity features")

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
