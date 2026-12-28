"""Immutable result types returned by the analyzer.

The UI only ever sees these plain data objects, never tensors or model
outputs, which keeps the SCD logic and the interface decoupled.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LanguageResult:
    """Detected language. Invariant: ``0 <= confidence <= 1``."""

    code: str
    name: str
    confidence: float


@dataclass(frozen=True)
class SentimentResult:
    """Sentiment verdict.

    Invariants: ``label`` is a key of ``scores``; ``scores`` sum to ~1;
    ``confidence == scores[label]`` and is the maximum score.
    """

    label: str
    confidence: float
    scores: dict[str, float]


@dataclass(frozen=True)
class TopicResult:
    """Zero-shot topic scores.

    Invariants: ``ranked`` is sorted by score descending, has one entry per
    candidate label, and every score is within ``[0, 1]`` (scores are
    independent per label, so they need not sum to 1).
    """

    ranked: tuple[tuple[str, float], ...]

    @property
    def top_label(self) -> str:
        return self.ranked[0][0]

    @property
    def scores(self) -> dict[str, float]:
        return dict(self.ranked)


@dataclass(frozen=True)
class SummaryResult:
    """Generated summary. ``truncated`` is True if the model could not read the whole input."""

    summary: str
    original_words: int
    summary_words: int
    truncated: bool = False

    @property
    def compression(self) -> float:
        """Fraction of the original length removed, within ``[0, 1]``."""
        if self.original_words == 0:
            return 0.0
        return max(0.0, 1.0 - self.summary_words / self.original_words)


@dataclass(frozen=True)
class AnalysisReport:
    """Full analysis of one piece of feedback.

    ``summary`` is None when the text is too short to be worth summarising; the
    reason is then recorded in ``notes``.
    """

    text: str
    language: LanguageResult
    sentiment: SentimentResult
    topics: TopicResult
    summary: SummaryResult | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BatchItem:
    """One review in a batch: exactly one of ``report`` / ``error`` is set."""

    index: int
    text: str
    report: AnalysisReport | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.report is not None


@dataclass(frozen=True)
class BatchReport:
    """Aggregated analysis of several reviews.

    Invariant: ``sum(sentiment_counts.values()) == succeeded`` and
    ``succeeded + failed == len(items)``.
    """

    items: tuple[BatchItem, ...]
    sentiment_counts: dict[str, int] = field(default_factory=dict)
    topic_counts: dict[str, int] = field(default_factory=dict)

    @property
    def succeeded(self) -> int:
        return sum(1 for item in self.items if item.ok)

    @property
    def failed(self) -> int:
        return len(self.items) - self.succeeded
