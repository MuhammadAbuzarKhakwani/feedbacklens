"""The SCD logic: sentiment analysis, topic classification and summarisation.

:class:`FeedbackAnalyzer` is the single entry point used by the UI. It knows
nothing about Gradio and nothing about PyTorch: models are injected through
the small interfaces in :mod:`feedbacklens.backends`.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import TypeVar

from . import config
from .backends import (
    HFSummarizer,
    HFTextClassifier,
    HFZeroShotClassifier,
    Summarizer,
    TextClassifier,
    ZeroShotClassifier,
)
from .config import DEFAULT_SETTINGS, Settings
from .errors import (
    FeedbackLensError,
    ModelInferenceError,
    TextTooShortError,
    UnsupportedLanguageError,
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
from .validation import count_words, parse_labels, split_reviews, validate_text

logger = logging.getLogger(__name__)
T = TypeVar("T")


class FeedbackAnalyzer:
    """Analyses customer feedback with pre-built Hugging Face models.

    Class invariants:
      * the four model backends and ``settings`` are set once in ``__init__``
        and never replaced;
      * every public method validates its input first, so a model is never
        called with empty, oversized or non-text input;
      * every public method either returns a result object that satisfies its
        documented postcondition or raises a ``FeedbackLensError`` subclass.
        No other exception type escapes this class.
    """

    def __init__(
        self,
        sentiment_model: TextClassifier,
        topic_model: ZeroShotClassifier,
        summarizer: Summarizer,
        language_model: TextClassifier,
        settings: Settings = DEFAULT_SETTINGS,
    ) -> None:
        self._sentiment_model = sentiment_model
        self._topic_model = topic_model
        self._summarizer = summarizer
        self._language_model = language_model
        self.settings = settings

    # ------------------------------------------------------------------ public

    def warm_up(self) -> None:
        """Load every model now instead of on first use.

        Postcondition: all backends that support loading are loaded.
        Raises:        ModelLoadError.
        """
        for backend in (
            self._language_model,
            self._sentiment_model,
            self._topic_model,
            self._summarizer,
        ):
            load = getattr(backend, "load", None)
            if callable(load):
                load()

    def detect_language(self, text: str) -> LanguageResult:
        """Identify the language of ``text``.

        Precondition:  ``text`` is a str that passes :func:`validate_text`.
        Postcondition: ``0 <= result.confidence <= 1``.
        Raises:        ValidationError, ModelError.
        """
        return self._detect_language(validate_text(text, self.settings))

    def analyze_sentiment(self, text: str) -> SentimentResult:
        """Classify ``text`` as positive, neutral or negative.

        Precondition:  ``text`` is valid English text (see :func:`validate_text`).
        Postcondition: ``result.label`` is the highest-scoring key of
                       ``result.scores`` and ``result.confidence`` is its score.
        Raises:        ValidationError (incl. UnsupportedLanguageError), ModelError.
        """
        cleaned = validate_text(text, self.settings)
        self._require_supported(self._detect_language(cleaned), cleaned)
        return self._sentiment(cleaned)

    def classify_topics(
        self, text: str, labels: str | Iterable[str] = config.DEFAULT_TOPICS
    ) -> TopicResult:
        """Score ``text`` against user-chosen topics (zero-shot classification).

        Precondition:  ``text`` is valid English text; ``labels`` satisfies
                       :func:`parse_labels`.
        Postcondition: ``result.ranked`` has one entry per distinct label, sorted
                       by score descending, each score within [0, 1].
        Raises:        ValidationError (incl. InvalidLabelsError), ModelError.
        """
        cleaned = validate_text(text, self.settings)
        parsed = parse_labels(labels, self.settings)
        self._require_supported(self._detect_language(cleaned), cleaned)
        return self._topics(cleaned, parsed)

    def summarize(self, text: str) -> SummaryResult:
        """Write a short summary of ``text``.

        Precondition:  ``text`` is valid English text with at least
                       ``settings.min_summary_words`` words.
        Postcondition: ``result.summary`` is non-empty and
                       ``result.original_words`` is the input word count.
        Raises:        TextTooShortError if there is too little to summarise;
                       other ValidationError subclasses; ModelError.
        """
        cleaned = validate_text(text, self.settings)
        words = count_words(cleaned)
        if words < self.settings.min_summary_words:
            raise TextTooShortError(
                f"There is too little text to summarise ({words} words). "
                f"Please enter at least {self.settings.min_summary_words} words."
            )
        self._require_supported(self._detect_language(cleaned), cleaned)
        return self._summary(cleaned)

    def analyze(
        self,
        text: str,
        labels: str | Iterable[str] = config.DEFAULT_TOPICS,
        *,
        include_summary: bool = True,
    ) -> AnalysisReport:
        """Run language detection, sentiment, topics and (optionally) a summary.

        Precondition:  as for :meth:`classify_topics`.
        Postcondition: ``report.summary`` is None exactly when no summary was
                       requested or the text is shorter than
                       ``settings.min_summary_words``; in the latter case
                       ``report.notes`` explains why.
        Raises:        ValidationError, ModelError.
        """
        cleaned = validate_text(text, self.settings)
        parsed = parse_labels(labels, self.settings)
        language = self._detect_language(cleaned)
        self._require_supported(language, cleaned)

        sentiment = self._sentiment(cleaned)
        topics = self._topics(cleaned, parsed)

        summary: SummaryResult | None = None
        notes: list[str] = []
        if include_summary:
            words = count_words(cleaned)
            if words >= self.settings.min_summary_words:
                summary = self._summary(cleaned)
                if summary.truncated:
                    notes.append(
                        "The text is longer than the summarisation model can read, "
                        "so the summary covers only the first part."
                    )
            else:
                notes.append(
                    f"No summary: the text has {words} words and is already short "
                    f"(summaries start at {self.settings.min_summary_words} words)."
                )
        return AnalysisReport(cleaned, language, sentiment, topics, summary, tuple(notes))

    def analyze_batch(
        self, reviews: str | Iterable[str], labels: str | Iterable[str] = config.DEFAULT_TOPICS
    ) -> BatchReport:
        """Analyse several reviews and aggregate the results.

        Precondition:  ``reviews`` is a str with one review per line, or an
                       iterable of str; it holds 1..``settings.max_batch_size``
                       reviews. ``labels`` satisfies :func:`parse_labels`.
        Postcondition: one :class:`BatchItem` per review, in input order. A
                       review that fails validation or inference is reported in
                       its own item and does not stop the batch.
        Raises:        ValidationError if the batch itself or the labels are
                       invalid.
        """
        if isinstance(reviews, str):
            texts = split_reviews(reviews, self.settings)
        else:
            texts = split_reviews("\n".join(str(r).replace("\n", " ") for r in reviews),
                                  self.settings)  # fmt: skip
        parsed = parse_labels(labels, self.settings)

        items: list[BatchItem] = []
        sentiments: Counter[str] = Counter()
        topics: Counter[str] = Counter()
        for index, text in enumerate(texts, start=1):
            try:
                report = self.analyze(text, parsed, include_summary=False)
            except FeedbackLensError as exc:
                items.append(BatchItem(index, text, error=exc.user_message))
                continue
            items.append(BatchItem(index, report.text, report=report))
            sentiments[report.sentiment.label] += 1
            topics[report.topics.top_label] += 1
        return BatchReport(tuple(items), dict(sentiments), dict(topics))

    # ----------------------------------------------------------------- private
    # Private helpers assume their text argument is already validated.

    def _detect_language(self, text: str) -> LanguageResult:
        scores = self._checked_scores(self._call_model(self._language_model.predict, text))
        code, confidence = max(scores.items(), key=lambda pair: pair[1])
        return LanguageResult(code, config.LANGUAGE_NAMES.get(code, code), confidence)

    def _require_supported(self, language: LanguageResult, text: str) -> None:
        """Raise UnsupportedLanguageError when we are confident the text is not supported.

        Very short or low-confidence detections are let through: rejecting
        "Great phone!" because a detector guessed wrong would be worse than
        analysing the occasional foreign phrase.
        """
        s = self.settings
        if language.code in s.supported_languages:
            return
        if language.confidence < s.language_confidence_threshold:
            return
        if count_words(text) < s.language_min_words:
            return
        raise UnsupportedLanguageError(
            f"This looks like {language.name}. Only English text is supported at the moment."
        )

    def _sentiment(self, text: str) -> SentimentResult:
        scores = self._checked_scores(self._call_model(self._sentiment_model.predict, text))
        label, confidence = max(scores.items(), key=lambda pair: pair[1])
        return SentimentResult(label, confidence, scores)

    def _topics(self, text: str, labels: tuple[str, ...]) -> TopicResult:
        scores = self._checked_scores(self._call_model(self._topic_model.predict, text, labels))
        if set(scores) != set(labels):
            logger.error("Topic model returned labels %s, expected %s", list(scores), labels)
            raise ModelInferenceError()
        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return TopicResult(tuple(ranked))

    def _summary(self, text: str) -> SummaryResult:
        output = self._call_model(
            self._summarizer.summarize,
            text,
            max_new_tokens=self.settings.summary_max_new_tokens,
            min_new_tokens=self.settings.summary_min_new_tokens,
        )
        try:
            summary, truncated = output
        except (TypeError, ValueError):
            raise ModelInferenceError() from None
        if not isinstance(summary, str) or not summary.strip():
            raise ModelInferenceError()
        summary = summary.strip()
        return SummaryResult(summary, count_words(text), count_words(summary), bool(truncated))

    @staticmethod
    def _call_model(fn: Callable[..., T], *args: object, **kwargs: object) -> T:
        """Call a backend, converting any unexpected failure into ModelInferenceError."""
        try:
            return fn(*args, **kwargs)
        except FeedbackLensError:
            raise
        except Exception as exc:
            logger.exception("Model backend raised an unexpected error")
            raise ModelInferenceError() from exc

    @staticmethod
    def _checked_scores(scores: object) -> dict[str, float]:
        """Verify a backend's postcondition: a non-empty mapping of finite scores in [0, 1]."""
        if not isinstance(scores, Mapping) or not scores:
            raise ModelInferenceError()
        checked: dict[str, float] = {}
        for label, score in scores.items():
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                raise ModelInferenceError()
            if not math.isfinite(score) or not -1e-6 <= score <= 1 + 1e-6:
                raise ModelInferenceError()
            checked[str(label)] = min(1.0, max(0.0, float(score)))
        return checked


def build_default_analyzer(
    device: str | None = None, settings: Settings = DEFAULT_SETTINGS
) -> FeedbackAnalyzer:
    """Create an analyzer wired to the default Hugging Face models.

    Models are downloaded and loaded lazily, on first use or on ``warm_up()``.
    """
    pinned = config.MODEL_REVISIONS.get
    return FeedbackAnalyzer(
        sentiment_model=HFTextClassifier(
            config.SENTIMENT_MODEL, device, pinned(config.SENTIMENT_MODEL)
        ),
        topic_model=HFZeroShotClassifier(config.TOPIC_MODEL, device, pinned(config.TOPIC_MODEL)),
        summarizer=HFSummarizer(config.SUMMARY_MODEL, device, pinned(config.SUMMARY_MODEL)),
        language_model=HFTextClassifier(
            config.LANGUAGE_MODEL, device, pinned(config.LANGUAGE_MODEL)
        ),
        settings=settings,
    )
