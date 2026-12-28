"""Central configuration: model identifiers and input limits.

Keeping every tunable value here means there are no magic numbers scattered
through the logic, and tests can build a :class:`Settings` with small limits.
"""

from __future__ import annotations

from dataclasses import dataclass

# Pre-built Hugging Face models (all free, ungated and openly licensed).
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"  # CC-BY-4.0
TOPIC_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"  # MIT
SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"  # Apache-2.0
LANGUAGE_MODEL = "papluca/xlm-roberta-base-language-detection"  # MIT

# Each model is pinned to an exact commit so results are reproducible and a
# changed upstream repository cannot silently alter (or break) the application.
# The summarisation model is pinned to the commit that ships safetensors
# weights: its main branch only has a legacy pickle file, which current PyTorch
# refuses to load because unpickling can execute arbitrary code.
MODEL_REVISIONS: dict[str, str] = {
    SENTIMENT_MODEL: "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7",
    TOPIC_MODEL: "8e7e5af5983a0ddb1a5b45a38b129ab69e2258e8",
    SUMMARY_MODEL: "e9f0c28b06171c3fc52cd02cc8481cb7350fd32e",
    LANGUAGE_MODEL: "9865598389ca9d95637462f743f683b51d75b87b",
}

DEFAULT_TOPICS: tuple[str, ...] = (
    "product quality",
    "price",
    "delivery",
    "customer service",
    "ease of use",
)

LANGUAGE_NAMES: dict[str, str] = {
    "ar": "Arabic", "bg": "Bulgarian", "de": "German", "el": "Greek",
    "en": "English", "es": "Spanish", "fr": "French", "hi": "Hindi",
    "it": "Italian", "ja": "Japanese", "nl": "Dutch", "pl": "Polish",
    "pt": "Portuguese", "ru": "Russian", "sw": "Swahili", "th": "Thai",
    "tr": "Turkish", "ur": "Urdu", "vi": "Vietnamese", "zh": "Chinese",
}  # fmt: skip


@dataclass(frozen=True)
class Settings:
    """Input limits and thresholds used by the analyzer.

    Invariant: every limit is positive and ``min_* <= max_*`` (checked in
    ``__post_init__``), so the analyzer never has to re-check its own settings.
    """

    min_chars: int = 3
    max_chars: int = 5000
    min_summary_words: int = 40
    min_labels: int = 2
    max_labels: int = 8
    max_label_chars: int = 40
    max_batch_size: int = 25
    supported_languages: tuple[str, ...] = ("en",)
    # A language verdict only blocks the request when the detector is this sure
    # and the text is long enough for detection to be reliable.
    language_confidence_threshold: float = 0.80
    language_min_words: int = 4
    summary_max_new_tokens: int = 130
    summary_min_new_tokens: int = 25

    def __post_init__(self) -> None:
        if not 0 < self.min_chars <= self.max_chars:
            raise ValueError("require 0 < min_chars <= max_chars")
        if not 0 < self.min_labels <= self.max_labels:
            raise ValueError("require 0 < min_labels <= max_labels")
        if self.max_batch_size < 1 or self.min_summary_words < 1:
            raise ValueError("max_batch_size and min_summary_words must be >= 1")
        if not 0.0 <= self.language_confidence_threshold <= 1.0:
            raise ValueError("language_confidence_threshold must be within [0, 1]")
        if not 0 < self.summary_min_new_tokens < self.summary_max_new_tokens:
            raise ValueError("require 0 < summary_min_new_tokens < summary_max_new_tokens")
        if not self.supported_languages:
            raise ValueError("at least one supported language is required")


DEFAULT_SETTINGS = Settings()
