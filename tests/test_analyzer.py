"""Unit tests for the SCD logic module (FeedbackAnalyzer) using fake models."""

from __future__ import annotations

import pytest
from conftest import (
    LONG_REVIEW,
    BrokenBackend,
    FakeClassifier,
    FakeSummarizer,
    KeywordSentiment,
)

from feedbacklens import (
    EmptyInputError,
    FeedbackLensError,
    InvalidLabelsError,
    ModelInferenceError,
    TextTooLongError,
    TextTooShortError,
    UnsupportedLanguageError,
)

# ------------------------------------------------------------------ sentiment


def test_sentiment_returns_top_label_and_confidence(analyzer):
    result = analyzer.analyze_sentiment("The camera is excellent.")
    assert result.label == "positive"
    assert result.confidence == pytest.approx(0.80)
    assert result.confidence == max(result.scores.values())
    assert sum(result.scores.values()) == pytest.approx(1.0)


def test_sentiment_passes_cleaned_text_to_the_model(make_analyzer):
    model = FakeClassifier({"negative": 0.7, "neutral": 0.2, "positive": 0.1})
    result = make_analyzer(sentiment_model=model).analyze_sentiment("  Awful\x00   service  ")
    assert model.calls == ["Awful service"]
    assert result.label == "negative"


@pytest.mark.parametrize("bad", ["", "   ", None, 123])
def test_sentiment_rejects_invalid_input_before_calling_any_model(make_analyzer, bad):
    sentiment, language = FakeClassifier({"positive": 1.0}), FakeClassifier({"en": 1.0})
    analyzer = make_analyzer(sentiment_model=sentiment, language_model=language)
    with pytest.raises(FeedbackLensError):
        analyzer.analyze_sentiment(bad)
    assert sentiment.calls == [] and language.calls == []


def test_empty_and_too_long_input_raise_specific_errors(analyzer):
    with pytest.raises(EmptyInputError):
        analyzer.analyze("")
    with pytest.raises(TextTooLongError):
        analyzer.analyze("long " * 1500)


# --------------------------------------------------------------------- topics


def test_topics_are_ranked_by_score(analyzer):
    result = analyzer.classify_topics("Arrived two weeks late.", "price, delivery, quality")
    assert [label for label, _ in result.ranked] == ["price", "delivery", "quality"]
    scores = [score for _, score in result.ranked]
    assert scores == sorted(scores, reverse=True)
    assert result.top_label == "price"
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_topics_reject_invalid_labels(analyzer):
    with pytest.raises(InvalidLabelsError):
        analyzer.classify_topics("Arrived two weeks late.", "delivery")


def test_topics_detect_a_model_that_drops_a_label(make_analyzer):
    class DropsLabels:
        def predict(self, text, labels):
            return {labels[0]: 0.9}

    with pytest.raises(ModelInferenceError):
        make_analyzer(topic_model=DropsLabels()).classify_topics("Late again.", "price, delivery")


# ------------------------------------------------------------------- summary


def test_summary_reports_word_counts_and_compression(analyzer):
    result = analyzer.summarize(LONG_REVIEW)
    assert result.summary == "Great laptop, slow delivery."
    assert result.summary_words == 4
    assert result.original_words == len(LONG_REVIEW.split())
    assert 0.9 < result.compression < 1.0
    assert result.truncated is False


def test_summary_uses_configured_generation_limits(make_analyzer, settings):
    summarizer = FakeSummarizer()
    make_analyzer(summarizer=summarizer).summarize(LONG_REVIEW)
    assert summarizer.calls[0]["max_new_tokens"] == settings.summary_max_new_tokens
    assert summarizer.calls[0]["min_new_tokens"] == settings.summary_min_new_tokens


def test_summary_refuses_text_that_is_already_short(make_analyzer):
    summarizer = FakeSummarizer()
    with pytest.raises(TextTooShortError, match="at least 40 words"):
        make_analyzer(summarizer=summarizer).summarize("Good phone, fast delivery.")
    assert summarizer.calls == []


@pytest.mark.parametrize("output", [("", False), ("   ", False), None, "just a string", (5, False)])
def test_summary_rejects_malformed_model_output(make_analyzer, output):
    class BadSummarizer:
        def summarize(self, text, **kwargs):
            return output

    with pytest.raises(ModelInferenceError):
        make_analyzer(summarizer=BadSummarizer()).summarize(LONG_REVIEW)


# ------------------------------------------------------------------ language


def test_unsupported_language_is_rejected_with_its_name(make_analyzer):
    analyzer = make_analyzer(language_model=FakeClassifier({"fr": 0.97, "en": 0.03}))
    with pytest.raises(UnsupportedLanguageError, match="French"):
        analyzer.analyze("Ce produit est vraiment excellent, je le recommande.")


def test_low_confidence_language_guess_does_not_block(make_analyzer):
    analyzer = make_analyzer(language_model=FakeClassifier({"nl": 0.55, "en": 0.45}))
    assert analyzer.analyze_sentiment("Super product, works well indeed.").label == "positive"


def test_very_short_text_is_not_blocked_by_language_detection(make_analyzer):
    analyzer = make_analyzer(language_model=FakeClassifier({"it": 0.95, "en": 0.05}))
    assert analyzer.analyze_sentiment("Great phone!").label == "positive"


def test_detect_language_returns_readable_name(analyzer):
    result = analyzer.detect_language("This is clearly English text.")
    assert (result.code, result.name) == ("en", "English")
    assert result.confidence == pytest.approx(0.99)


# ------------------------------------------------------------ model failures


@pytest.mark.parametrize("broken", ["sentiment_model", "topic_model", "language_model"])
def test_model_crash_becomes_model_inference_error(make_analyzer, broken):
    analyzer = make_analyzer(**{broken: BrokenBackend()})
    with pytest.raises(ModelInferenceError) as excinfo:
        analyzer.analyze("The product stopped working after a week.")
    # The user-facing message must not leak internals such as the stack trace.
    assert "CUDA" not in excinfo.value.user_message
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_summarizer_crash_becomes_model_inference_error(make_analyzer):
    with pytest.raises(ModelInferenceError):
        make_analyzer(summarizer=BrokenBackend()).summarize(LONG_REVIEW)


@pytest.mark.parametrize(
    "scores",
    [{}, None, {"positive": float("nan")}, {"positive": 1.7}, {"positive": "high"}, [0.2, 0.8]],
)
def test_invalid_model_scores_are_detected(make_analyzer, scores):
    analyzer = make_analyzer(sentiment_model=FakeClassifier(scores))
    if scores is None or isinstance(scores, list):
        analyzer._sentiment_model.predict = lambda text: scores
    with pytest.raises(ModelInferenceError):
        analyzer.analyze_sentiment("The product is fine.")


# ------------------------------------------------------------ full analysis


def test_analyze_long_text_includes_summary(analyzer):
    report = analyzer.analyze(LONG_REVIEW, "delivery, product quality, price")
    assert report.language.code == "en"
    assert report.sentiment.label == "positive"
    assert report.topics.top_label == "delivery"
    assert report.summary is not None and report.summary.summary
    assert report.notes == ()


def test_analyze_short_text_skips_summary_and_says_why(make_analyzer):
    summarizer = FakeSummarizer()
    report = make_analyzer(summarizer=summarizer).analyze("Fast delivery, great price.")
    assert report.summary is None
    assert summarizer.calls == []
    assert "No summary" in report.notes[0]


def test_analyze_notes_when_summary_input_was_truncated(make_analyzer):
    report = make_analyzer(summarizer=FakeSummarizer(truncated=True)).analyze(LONG_REVIEW)
    assert report.summary.truncated is True
    assert "first part" in report.notes[0]


def test_analyze_can_skip_summary_on_request(make_analyzer):
    summarizer = FakeSummarizer()
    report = make_analyzer(summarizer=summarizer).analyze(LONG_REVIEW, include_summary=False)
    assert report.summary is None and report.notes == () and summarizer.calls == []


# --------------------------------------------------------------------- batch


def test_batch_aggregates_sentiment_and_topics(make_analyzer):
    analyzer = make_analyzer(sentiment_model=KeywordSentiment())
    batch = analyzer.analyze_batch(
        "Great screen and good sound\nTerrible battery life\nIt is a phone\nReally good value",
        "price, delivery",
    )
    assert [item.index for item in batch.items] == [1, 2, 3, 4]
    assert batch.sentiment_counts == {"positive": 2, "negative": 1, "neutral": 1}
    assert batch.topic_counts == {"price": 4}
    assert (batch.succeeded, batch.failed) == (4, 0)


def test_batch_keeps_going_when_one_review_is_invalid(make_analyzer):
    analyzer = make_analyzer(sentiment_model=KeywordSentiment())
    batch = analyzer.analyze_batch(["Good product", "12345", "Bad packaging"])
    assert [item.ok for item in batch.items] == [True, False, True]
    assert "no words" in batch.items[1].error
    assert (batch.succeeded, batch.failed) == (2, 1)
    assert sum(batch.sentiment_counts.values()) == batch.succeeded


def test_batch_rejects_empty_and_oversized_batches(analyzer):
    with pytest.raises(EmptyInputError):
        analyzer.analyze_batch("\n\n")
    with pytest.raises(TextTooLongError):
        analyzer.analyze_batch(["A fine product"] * 26)


# ------------------------------------------------------------------ warm-up


def test_warm_up_loads_backends_that_support_it(make_analyzer):
    class Loadable(FakeClassifier):
        loaded = False

        def load(self):
            self.loaded = True

    model = Loadable({"positive": 1.0})
    make_analyzer(sentiment_model=model).warm_up()  # fakes without load() are skipped
    assert model.loaded is True
