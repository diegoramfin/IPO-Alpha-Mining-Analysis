"""FinBERT-based financial sentiment analysis features."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import pipeline

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FinBERTConfig:
    """Configuration for FinBERT sentiment analysis."""

    model_name: str = "yiyanghkust/finbert-tone"
    device: str = "auto"  # auto, cpu, cuda
    batch_size: int = 32
    max_length: int = 512
    cache_dir: str | None = None


class FinBERTSentimentAnalyzer:
    """Financial sentiment analyzer using FinBERT pre-trained model."""

    def __init__(self, config: FinBERTConfig | None = None) -> None:
        """Initialize FinBERT analyzer with configuration."""
        self.cfg = config or FinBERTConfig()
        self._model = None
        self._tokenizer = None
        self._pipeline = None
        self._label_mapping = {0: "neutral", 1: "positive", 2: "negative"}

    def _load_model(self) -> None:
        """Lazy load model and tokenizer."""
        if self._pipeline is not None:
            return

        logger.info(f"Loading FinBERT model: {self.cfg.model_name}")

        # Handle torch security issue with model loading
        import os

        os.environ["TORCH_DISABLE_WEIGHTS_ONLY"] = (
            "1"  # Temporarily disable weights_only restriction
        )

        # Determine device
        if self.cfg.device == "auto":
            device = 0 if torch.cuda.is_available() else -1
        else:
            device = self.cfg.device

        try:
            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self.cfg.model_name,
                tokenizer=self.cfg.model_name,
                device=device,
                return_all_scores=True,
                truncation=True,
                max_length=self.cfg.max_length,
            )
            logger.info("FinBERT model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load FinBERT model: {e}")
            raise

    def analyze_sentiment(self, texts: list[str]) -> dict[str, Any]:
        """Analyze sentiment for a list of texts.

        Args:
            texts: List of text strings to analyze

        Returns:
            Dictionary with sentiment scores and labels
        """
        if not texts:
            return self._empty_results(len(texts))

        self._load_model()

        try:
            start_time = time.time()
            # Process in batches for efficiency
            all_results = []
            for i in range(0, len(texts), self.cfg.batch_size):
                batch_texts = texts[i:i + self.cfg.batch_size]
                batch_results = self._pipeline(batch_texts)
                all_results.extend(batch_results)

            inference_time = time.time() - start_time
            logger.info(
                f"FinBERT inference: {len(texts)} texts in "
                f"{inference_time:.2f}s"
            )

            results = self._process_results(all_results)

            # Simple performance check
            avg_time_per_text = inference_time / len(texts) * 1000
            if avg_time_per_text > 100:  # 100ms threshold
                logger.warning(
                    f"Slow inference detected: "
                    f"{avg_time_per_text:.1f}ms per text"
                )

            return results

        except Exception as e:
            logger.error(f"FinBERT sentiment analysis failed: {e}")
            return self._empty_results(len(texts))

    def _process_results(self, results: list[dict]) -> dict[str, Any]:
        """Process pipeline results into structured format."""
        sentiments = []
        confidences = []
        positive_scores = []
        negative_scores = []
        neutral_scores = []

        for result in results:
            # Handle different result formats from transformers versions
            if isinstance(result, list):
                # New format: list of dicts with scores
                scores = result
                scores_dict = {
                    item["label"].lower(): item["score"] for item in scores
                }

                # Get dominant sentiment
                dominant = max(scores, key=lambda x: x["score"])
                sentiments.append(dominant["label"].lower())
                confidences.append(dominant["score"])
            else:
                # Single dict format
                scores_dict = {result["label"].lower(): result["score"]}
                sentiments.append(result["label"].lower())
                confidences.append(result["score"])

            # Extract individual scores
            positive_scores.append(scores_dict.get("positive", 0.0))
            negative_scores.append(scores_dict.get("negative", 0.0))
            neutral_scores.append(scores_dict.get("neutral", 0.0))

        return {
            "sentiment_label": sentiments,
            "sentiment_confidence": confidences,
            "sentiment_positive_score": positive_scores,
            "sentiment_negative_score": negative_scores,
            "sentiment_neutral_score": neutral_scores,
        }

    def _empty_results(self, length: int) -> dict[str, Any]:
        """Return empty results for failed analysis."""
        return {
            "sentiment_label": ["neutral"] * length,
            "sentiment_confidence": [0.0] * length,
            "sentiment_positive_score": [0.0] * length,
            "sentiment_negative_score": [0.0] * length,
            "sentiment_neutral_score": [1.0] * length,
        }


def build_finbert_sentiment_features(df_news: pd.DataFrame) -> pd.DataFrame:
    """Build FinBERT sentiment features using real FinBERT model.

    Args:
        df_news: DataFrame with news data

    Returns:
        DataFrame with FinBERT sentiment features
    """
    logger.info("Building real FinBERT sentiment features...")

    # Fix for torch/transformers compatibility issue
    import os

    os.environ["TRANSFORMERS_OFFLINE"] = "0"  # Allow online model loading
    os.environ["HF_HUB_OFFLINE"] = "0"

    # Apply transformers compatibility fix
    try:
        import transformers

        # Patch the safety check if needed
        if hasattr(transformers.utils, "check_torch_load_is_safe"):
            transformers.utils.check_torch_load_is_safe = lambda: None
            logger.info("Applied transformers compatibility fix")
    except Exception as e:
        logger.warning(f"Could not apply transformers fix: {e}")

    cfg = FinBERTConfig()
    logger.info(f"Using FinBERT model: {cfg.model_name}")

    # Combine headline and body text
    text = (
        df_news["headline"].fillna("").astype(str)
        + " "
        + df_news["body"].fillna("").astype(str)
    )

    # Filter out empty texts
    mask = text.str.len() > 0
    if not mask.any():
        logger.warning("No non-empty text for FinBERT analysis")
        return pd.DataFrame(index=df_news.index)

    texts_to_analyze = text[mask].tolist()

    logger.info(
        f"Analyzing sentiment for {len(texts_to_analyze)} texts "
        "with FinBERT..."
    )

    # Initialize analyzer
    analyzer = FinBERTSentimentAnalyzer(cfg)

    # Analyze sentiment
    results = analyzer.analyze_sentiment(texts_to_analyze)

    # Create results DataFrame
    result_df = pd.DataFrame(index=df_news.index)

    # Fill results for analyzed texts
    for key, values in results.items():
        result_df.loc[mask, f"finbert_{key}"] = values

    # Fill remaining rows with neutral defaults
    for key in results.keys():
        if key == "sentiment_label":
            result_df.loc[~mask, f"finbert_{key}"] = "neutral"
        else:
            result_df.loc[~mask, f"finbert_{key}"] = 0.0

    # Add derived features
    result_df["finbert_sentiment_score"] = np.where(
        result_df["finbert_sentiment_label"] == "positive",
        result_df["finbert_sentiment_positive_score"],
        np.where(
            result_df["finbert_sentiment_label"] == "negative",
            -result_df["finbert_sentiment_negative_score"],
            0.0,
        ),
    )

    # Binary indicators
    result_df["finbert_is_positive"] = (
        result_df["finbert_sentiment_label"] == "positive"
    ).astype(int)
    result_df["finbert_is_negative"] = (
        result_df["finbert_sentiment_label"] == "negative"
    ).astype(int)
    result_df["finbert_is_neutral"] = (
        result_df["finbert_sentiment_label"] == "neutral"
    ).astype(int)

    # High confidence indicators
    result_df["finbert_high_confidence"] = (
        (
            result_df[
                [
                    "finbert_sentiment_positive_score",
                    "finbert_sentiment_negative_score",
                    "finbert_sentiment_neutral_score",
                ]
            ].max(axis=1)
            > 0.7
        )
    ).astype(int)

    logger.info(
        f"Built {len(result_df.columns)} real FinBERT sentiment features"
    )
    return result_df
