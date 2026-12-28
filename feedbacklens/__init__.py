"""Feedback Insight: sentiment, topic and summary analysis of customer feedback."""

from .analyzer import FeedbackAnalyzer, build_default_analyzer
from .config import DEFAULT_SETTINGS, DEFAULT_TOPICS, Settings
from .errors import (
    EmptyInputError,
    FeedbackLensError,
    InvalidLabelsError,
    ModelError,
    ModelInferenceError,
    ModelLoadError,
    TextTooLongError,
    TextTooShortError,
    UnsupportedLanguageError,
    ValidationError,
)
from .results import (
    AnalysisReport,
    BatchItem,
    BatchReport,
    LanguageResult,
    SentimentResult,
    SummaryResult,
    TopicResult,
)

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_SETTINGS",
    "DEFAULT_TOPICS",
    "AnalysisReport",
    "BatchItem",
    "BatchReport",
    "EmptyInputError",
    "FeedbackAnalyzer",
    "FeedbackLensError",
    "InvalidLabelsError",
    "LanguageResult",
    "ModelError",
    "ModelInferenceError",
    "ModelLoadError",
    "SentimentResult",
    "Settings",
    "SummaryResult",
    "TextTooLongError",
    "TextTooShortError",
    "TopicResult",
    "UnsupportedLanguageError",
    "ValidationError",
    "build_default_analyzer",
]
