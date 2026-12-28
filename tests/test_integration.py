"""End-to-end tests against the real Hugging Face models.

Skipped by default because they download about 3 GB and take a while on CPU.
Run with:  RUN_INTEGRATION=1 pytest -m integration
"""

from __future__ import annotations

import os

import pytest
from conftest import LONG_REVIEW

from feedbacklens import UnsupportedLanguageError, build_default_analyzer

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1"),
]


@pytest.fixture(scope="module")
def real_analyzer():
    return build_default_analyzer(device="cpu")


def test_positive_and_negative_reviews(real_analyzer):
    happy = real_analyzer.analyze_sentiment("I love this phone, it is fantastic!")
    angry = real_analyzer.analyze_sentiment("Worst purchase ever, it broke in a day.")
    assert (happy.label, angry.label) == ("positive", "negative")


def test_topic_classification_finds_delivery(real_analyzer):
    result = real_analyzer.classify_topics(
        "The parcel arrived ten days late and the courier never called.",
        "price, delivery, product quality",
    )
    assert result.top_label == "delivery"


def test_full_report_on_long_review(real_analyzer):
    report = real_analyzer.analyze(LONG_REVIEW)
    assert report.language.code == "en"
    assert report.sentiment.label == "positive"
    assert report.summary is not None
    assert report.summary.summary_words < report.summary.original_words


def test_short_english_text_is_not_rejected(real_analyzer):
    assert real_analyzer.analyze("Great phone!").sentiment.label == "positive"


def test_french_text_is_rejected(real_analyzer):
    with pytest.raises(UnsupportedLanguageError, match="French"):
        real_analyzer.analyze("Ce produit est vraiment excellent, je le recommande à tous.")
