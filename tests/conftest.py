"""Test doubles and fixtures.

The unit tests never download or run a real model: the analyzer receives fake
backends that implement the same interfaces. This keeps the suite fast
(well under a second) and deterministic.
"""

from __future__ import annotations

import pytest

from feedbacklens import FeedbackAnalyzer, Settings

LONG_REVIEW = (
    "I bought this laptop three weeks ago and I have used it every day since. "
    "The screen is bright and sharp, the keyboard feels great, and the battery "
    "easily lasts a full working day. Delivery took longer than promised and the "
    "box arrived slightly damaged, but customer service replied within an hour "
    "and offered a partial refund without any argument. Overall I am very happy."
)


class FakeClassifier:
    """Returns a fixed score table and records every call."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[str] = []

    def predict(self, text: str) -> dict[str, float]:
        self.calls.append(text)
        return dict(self.scores)


class KeywordSentiment(FakeClassifier):
    """Tiny rule-based stand-in so batch tests get different labels per review."""

    def __init__(self) -> None:
        super().__init__({})

    def predict(self, text: str) -> dict[str, float]:
        self.calls.append(text)
        lowered = text.lower()
        if "bad" in lowered or "terrible" in lowered:
            return {"negative": 0.9, "neutral": 0.07, "positive": 0.03}
        if "good" in lowered or "great" in lowered:
            return {"negative": 0.02, "neutral": 0.08, "positive": 0.9}
        return {"negative": 0.1, "neutral": 0.8, "positive": 0.1}


class FakeZeroShot:
    """Gives the first label the highest score, then decreasing scores."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def predict(self, text: str, labels: tuple[str, ...]) -> dict[str, float]:
        self.calls.append((text, labels))
        return {label: round(0.9 - 0.1 * i, 2) for i, label in enumerate(labels)}


class FakeSummarizer:
    def __init__(self, summary: str = "Great laptop, slow delivery.", truncated: bool = False):
        self.summary = summary
        self.truncated = truncated
        self.calls: list[dict] = []

    def summarize(self, text: str, *, max_new_tokens: int, min_new_tokens: int):
        self.calls.append(
            {"text": text, "max_new_tokens": max_new_tokens, "min_new_tokens": min_new_tokens}
        )
        return self.summary, self.truncated


class BrokenBackend:
    """Simulates a model that crashes (out of memory, network loss, ...)."""

    def predict(self, *args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    def summarize(self, *args, **kwargs):
        raise RuntimeError("CUDA out of memory")


ENGLISH = {"en": 0.99, "fr": 0.01}
POSITIVE = {"negative": 0.05, "neutral": 0.15, "positive": 0.80}


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def make_analyzer(settings):
    """Factory so a test can replace any single backend."""

    def _make(**overrides) -> FeedbackAnalyzer:
        parts = {
            "sentiment_model": FakeClassifier(POSITIVE),
            "topic_model": FakeZeroShot(),
            "summarizer": FakeSummarizer(),
            "language_model": FakeClassifier(ENGLISH),
            "settings": settings,
        }
        parts.update(overrides)
        return FeedbackAnalyzer(**parts)

    return _make


@pytest.fixture
def analyzer(make_analyzer) -> FeedbackAnalyzer:
    return make_analyzer()
