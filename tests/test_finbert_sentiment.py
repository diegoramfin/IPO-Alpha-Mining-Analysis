"""Unit tests for FinBERT sentiment analysis functionality.

Tests FinBERT configuration, analyzer class, feature extraction,
and hybrid sentiment analysis with comprehensive error handling.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.features.basic_text_features import \
    build_hybrid_sentiment_features  # noqa: E402
# Import FinBERT modules
from src.features.finbert_sentiment import FinBERTConfig  # noqa: E402
from src.features.finbert_sentiment import (  # noqa: E402
    FinBERTSentimentAnalyzer, build_finbert_sentiment_features)


class TestFinBERTConfig(unittest.TestCase):
    """Test FinBERT configuration dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = FinBERTConfig()

        assert config.model_name == "yiyanghkust/finbert-tone"
        assert config.device == "auto"
        assert config.batch_size == 32
        assert config.max_length == 512
        assert config.cache_dir is None

    def test_custom_config(self):
        """Test custom configuration values."""
        config = FinBERTConfig(
            model_name="custom/finbert",
            device="cpu",
            batch_size=16,
            max_length=256,
            cache_dir="/tmp/cache",
        )

        assert config.model_name == "custom/finbert"
        assert config.device == "cpu"
        assert config.batch_size == 16
        assert config.max_length == 256
        assert config.cache_dir == "/tmp/cache"


class TestFinBERTSentimentAnalyzer(unittest.TestCase):
    """Test FinBERT sentiment analyzer class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = FinBERTConfig(batch_size=2)
        self.analyzer = FinBERTSentimentAnalyzer(self.config)

    def test_initialization(self):
        """Test analyzer initialization."""
        assert self.analyzer.cfg == self.config
        assert self.analyzer._model is None
        assert self.analyzer._tokenizer is None
        assert self.analyzer._pipeline is None
        assert self.analyzer._label_mapping == {
            0: "neutral",
            1: "positive",
            2: "negative",
        }

    @patch("src.features.finbert_sentiment.pipeline")
    @patch("src.features.finbert_sentiment.torch.cuda.is_available")
    def test_load_model_success(self, mock_cuda, mock_pipeline_func):
        """Test successful model loading."""
        mock_cuda.return_value = False
        mock_pipeline = Mock()
        mock_pipeline_func.return_value = mock_pipeline

        self.analyzer._load_model()

        assert self.analyzer._pipeline == mock_pipeline
        mock_pipeline_func.assert_called_once_with(
            "sentiment-analysis",
            model=self.config.model_name,
            tokenizer=self.config.model_name,
            device=-1,
            return_all_scores=True,
            truncation=True,
            max_length=self.config.max_length,
            cache_dir=self.config.cache_dir,
        )

    @patch("src.features.finbert_sentiment.pipeline")
    @patch("src.features.finbert_sentiment.torch.cuda.is_available")
    def test_load_model_cuda_available(self, mock_cuda, mock_pipeline_func):
        """Test model loading with CUDA available."""
        mock_cuda.return_value = True
        mock_pipeline = Mock()
        mock_pipeline_func.return_value = mock_pipeline

        self.analyzer._load_model()

        mock_pipeline_func.assert_called_once_with(
            "sentiment-analysis",
            model=self.config.model_name,
            tokenizer=self.config.model_name,
            device=0,
            return_all_scores=True,
            truncation=True,
            max_length=self.config.max_length,
            cache_dir=self.config.cache_dir,
        )

    @patch("src.features.finbert_sentiment.pipeline")
    def test_load_model_failure(self, mock_pipeline_func):
        """Test model loading failure handling."""
        mock_pipeline_func.side_effect = Exception("Model loading failed")

        with pytest.raises(Exception, match="Model loading failed"):
            self.analyzer._load_model()

    def test_analyze_sentiment_empty_list(self):
        """Test sentiment analysis with empty text list."""
        result = self.analyzer.analyze_sentiment([])

        expected_keys = [
            "sentiment_label",
            "sentiment_confidence",
            "sentiment_positive_score",
            "sentiment_negative_score",
            "sentiment_neutral_score",
        ]

        for key in expected_keys:
            assert key in result
            assert result[key] == []

    @patch.object(FinBERTSentimentAnalyzer, "_load_model")
    @patch.object(FinBERTSentimentAnalyzer, "_process_results")
    def test_analyze_sentiment_success(self, mock_process, mock_load):
        """Test successful sentiment analysis."""
        mock_load.return_value = None
        mock_process.return_value = {
            "sentiment_label": ["positive", "negative"],
            "sentiment_confidence": [0.9, 0.8],
            "sentiment_positive_score": [0.9, 0.1],
            "sentiment_negative_score": [0.05, 0.8],
            "sentiment_neutral_score": [0.05, 0.1],
        }

        # Mock the pipeline
        mock_pipeline = Mock()
        mock_pipeline.return_value = [
            [{"label": "POSITIVE", "score": 0.9}],
            [{"label": "NEGATIVE", "score": 0.8}],
        ]
        self.analyzer._pipeline = mock_pipeline

        texts = ["Good news", "Bad news"]
        result = self.analyzer.analyze_sentiment(texts)

        mock_load.assert_called_once()
        assert len(result["sentiment_label"]) == 2
        assert result["sentiment_label"][0] == "positive"
        assert result["sentiment_label"][1] == "negative"

    @patch.object(FinBERTSentimentAnalyzer, "_load_model")
    def test_analyze_sentiment_failure(self, mock_load):
        """Test sentiment analysis failure handling."""
        mock_load.side_effect = Exception("Model loading failed")

        texts = ["Test text"]
        result = self.analyzer.analyze_sentiment(texts)

        # Should return empty results on failure
        assert result["sentiment_label"] == ["neutral"]
        assert result["sentiment_confidence"] == [0.0]

    def test_process_results(self):
        """Test results processing."""
        mock_results = [
            [
                {"label": "POSITIVE", "score": 0.8},
                {"label": "NEGATIVE", "score": 0.1},
                {"label": "NEUTRAL", "score": 0.1},
            ],
            [
                {"label": "NEGATIVE", "score": 0.7},
                {"label": "NEUTRAL", "score": 0.2},
                {"label": "POSITIVE", "score": 0.1},
            ],
        ]

        result = self.analyzer._process_results(mock_results)

        assert result["sentiment_label"] == ["positive", "negative"]
        assert result["sentiment_confidence"] == [0.8, 0.7]
        assert result["sentiment_positive_score"] == [0.8, 0.1]
        assert result["sentiment_negative_score"] == [0.1, 0.7]
        assert result["sentiment_neutral_score"] == [0.1, 0.2]

    def test_empty_results(self):
        """Test empty results generation."""
        result = self.analyzer._empty_results(3)

        assert len(result["sentiment_label"]) == 3
        assert all(label == "neutral" for label in result["sentiment_label"])
        assert all(conf == 0.0 for conf in result["sentiment_confidence"])
        assert all(pos == 0.0 for pos in result["sentiment_positive_score"])
        assert all(neg == 0.0 for neg in result["sentiment_negative_score"])
        assert all(neu == 1.0 for neu in result["sentiment_neutral_score"])


class TestFinBERTFeatureExtraction(unittest.TestCase):
    """Test FinBERT feature extraction functions."""

    def setUp(self):
        """Set up test data."""
        self.sample_news = pd.DataFrame(
            {
                "headline": [
                    "Company reports strong earnings",
                    "Stock falls on disappointing results",
                    "Market remains stable",
                ],
                "body": [
                    "Revenue increased by 25%",
                    "Losses exceeded expectations",
                    "Trading volume average",
                ],
            }
        )

    @patch("src.features.finbert_sentiment.FinBERTSentimentAnalyzer")
    def test_build_finbert_features_success(self, mock_analyzer_class):
        """Test successful FinBERT feature extraction."""
        # Mock analyzer
        mock_analyzer = Mock()
        mock_analyzer_class.return_value = mock_analyzer
        mock_analyzer.analyze_sentiment.return_value = {
            "sentiment_label": ["positive", "negative", "neutral"],
            "sentiment_confidence": [0.9, 0.8, 0.7],
            "sentiment_positive_score": [0.9, 0.1, 0.2],
            "sentiment_negative_score": [0.05, 0.8, 0.1],
            "sentiment_neutral_score": [0.05, 0.1, 0.7],
        }

        result = build_finbert_sentiment_features(self.sample_news)

        # Check structure
        assert len(result) == len(self.sample_news)
        assert "finbert_sentiment_label" in result.columns
        assert "finbert_sentiment_score" in result.columns
        assert "finbert_is_positive" in result.columns
        assert "finbert_is_negative" in result.columns
        assert "finbert_is_neutral" in result.columns
        assert "finbert_high_confidence" in result.columns

        # Check values
        assert result["finbert_sentiment_label"].iloc[0] == "positive"
        assert result["finbert_sentiment_label"].iloc[1] == "negative"
        assert result["finbert_sentiment_label"].iloc[2] == "neutral"
        assert result["finbert_is_positive"].iloc[0] == 1
        assert result["finbert_is_negative"].iloc[1] == 1
        assert result["finbert_is_neutral"].iloc[2] == 1

    def test_build_finbert_features_empty_text(self):
        """Test FinBERT feature extraction with empty text."""
        empty_news = pd.DataFrame({"headline": ["", ""], "body": ["", ""]})

        result = build_finbert_sentiment_features(empty_news)

        assert len(result) == len(empty_news)
        # Should return empty DataFrame with correct index
        assert len(result.columns) == 0

    @patch("src.features.finbert_sentiment.FinBERTSentimentAnalyzer")
    def test_build_finbert_features_failure(self, mock_analyzer_class):
        """Test FinBERT feature extraction failure handling."""
        mock_analyzer = Mock()
        mock_analyzer_class.return_value = mock_analyzer
        mock_analyzer.analyze_sentiment.side_effect = Exception(
            "Analysis failed"
        )

        result = build_finbert_sentiment_features(self.sample_news)

        # Should return empty DataFrame on failure
        assert len(result) == len(self.sample_news)
        assert len(result.columns) == 0


class TestHybridSentimentFeatures(unittest.TestCase):
    """Test hybrid sentiment feature extraction."""

    def setUp(self):
        """Set up test data."""
        self.sample_news = pd.DataFrame(
            {
                "headline": [
                    "Company reports strong earnings",
                    "Stock falls on disappointing results",
                ],
                "body": [
                    "Revenue increased by 25%",
                    "Losses exceeded expectations",
                ],
            }
        )

    @patch("src.features.basic_text_features.build_finbert_sentiment_features")
    def test_build_hybrid_features_success(self, mock_finbert):
        """Test successful hybrid feature extraction."""
        # Mock FinBERT results
        mock_finbert.return_value = pd.DataFrame(
            {
                "finbert_sentiment_score": [0.8, -0.7],
                "finbert_sentiment_label": ["positive", "negative"],
                "finbert_sentiment_confidence": [0.9, 0.8],
            },
            index=self.sample_news.index,
        )

        result = build_hybrid_sentiment_features(self.sample_news)

        # Check both lexicon and FinBERT features are present
        assert "sentiment_net" in result.columns  # Lexicon feature
        assert "finbert_sentiment_score" in result.columns  # FinBERT feature
        assert "sentiment_agreement" in result.columns  # Comparison feature

        # Check agreement calculation
        # First text: positive lexicon (gain) + positive FinBERT
        # = agreement (1)
        # Second text: negative lexicon (loss) + negative FinBERT
        # = agreement (1)
        assert result["sentiment_agreement"].iloc[0] == 1
        assert result["sentiment_agreement"].iloc[1] == 1

    @patch("src.features.basic_text_features.build_finbert_sentiment_features")
    def test_build_hybrid_features_disagreement(self, mock_finbert):
        """Test hybrid feature extraction with disagreement."""
        # Mock FinBERT results (opposite of lexicon)
        mock_finbert.return_value = pd.DataFrame(
            {
                "finbert_sentiment_score": [-0.8, 0.7],  # Opposite of lexicon
                "finbert_sentiment_label": ["negative", "positive"],
                "finbert_sentiment_confidence": [0.9, 0.8],
            },
            index=self.sample_news.index,
        )

        result = build_hybrid_sentiment_features(self.sample_news)

        # Check disagreement calculation
        # First text: positive lexicon + negative FinBERT = disagreement (0)
        # Second text: negative lexicon + positive FinBERT = disagreement (0)
        assert result["sentiment_agreement"].iloc[0] == 0
        assert result["sentiment_agreement"].iloc[1] == 0

    @patch("src.features.basic_text_features.build_finbert_sentiment_features")
    def test_build_hybrid_features_finbert_failure(self, mock_finbert):
        """Test hybrid feature extraction with FinBERT failure."""
        mock_finbert.side_effect = Exception("FinBERT failed")

        result = build_hybrid_sentiment_features(self.sample_news)

        # Should still have lexicon features
        assert "sentiment_net" in result.columns
        assert len(result) == len(self.sample_news)

        # Should not have agreement feature (FinBERT features missing)
        assert "sentiment_agreement" not in result.columns


class TestIntegration(unittest.TestCase):
    """Integration tests for FinBERT sentiment analysis."""

    def setUp(self):
        """Set up integration test data."""
        self.sample_news = pd.DataFrame(
            {
                "headline": [
                    "Company reports strong earnings growth",
                    "Stock plunges on disappointing quarterly results",
                    "Market shows mixed performance amid uncertainty",
                    "Analysts upgrade stock price target",
                    "Concerns grow over regulatory challenges",
                ],
                "body": [
                    "Revenue increased by 25% year-over-year, "
                    "exceeding analyst expectations",
                    "Net loss of $50M reported, missing "
                    "consensus estimates by wide margin",
                    "Trading volume remains average with no "
                    "clear directional bias",
                    "Price target raised from $100 to $120 "
                    "based on strong fundamentals",
                    "New compliance requirements may impact "
                    "profitability in coming quarters",
                ],
            }
        )

    @patch("src.features.finbert_sentiment.FinBERTSentimentAnalyzer")
    def test_end_to_end_hybrid_analysis(self, mock_analyzer_class):
        """Test end-to-end hybrid sentiment analysis."""
        # Mock realistic FinBERT results
        mock_analyzer = Mock()
        mock_analyzer_class.return_value = mock_analyzer
        mock_analyzer.analyze_sentiment.return_value = {
            "sentiment_label": [
                "positive",
                "negative",
                "neutral",
                "positive",
                "negative",
            ],
            "sentiment_confidence": [0.92, 0.87, 0.65, 0.89, 0.78],
            "sentiment_positive_score": [0.92, 0.05, 0.25, 0.89, 0.12],
            "sentiment_negative_score": [0.03, 0.87, 0.15, 0.04, 0.78],
            "sentiment_neutral_score": [0.05, 0.08, 0.60, 0.07, 0.10],
        }

        result = build_hybrid_sentiment_features(self.sample_news)

        # Verify comprehensive feature set
        expected_lexicon_features = [
            "sentiment_positive_count",
            "sentiment_negative_count",
            "sentiment_net",
            "sentiment_ratio",
            "sentiment_has_positive",
            "sentiment_has_negative",
        ]
        expected_finbert_features = [
            "finbert_sentiment_label",
            "finbert_sentiment_confidence",
            "finbert_sentiment_positive_score",
            "finbert_sentiment_negative_score",
            "finbert_sentiment_neutral_score",
            "finbert_sentiment_score",
            "finbert_is_positive",
            "finbert_is_negative",
            "finbert_is_neutral",
            "finbert_high_confidence",
        ]

        for feature in expected_lexicon_features:
            assert (
                feature in result.columns
            ), f"Missing lexicon feature: {feature}"

        for feature in expected_finbert_features:
            assert (
                feature in result.columns
            ), f"Missing FinBERT feature: {feature}"

        # Verify agreement analysis
        assert "sentiment_agreement" in result.columns
        assert len(result) == len(self.sample_news)

        # Verify data types
        assert result["sentiment_net"].dtype in [np.int64, np.float64]
        assert result["finbert_sentiment_score"].dtype in [
            np.int64,
            np.float64,
        ]
        assert result["sentiment_agreement"].dtype in [np.int64, np.bool_]


if __name__ == "__main__":
    pytest.main([__file__])
