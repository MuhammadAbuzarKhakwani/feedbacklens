"""Input validation and normalisation.

Pure functions with no model or UI dependency. Every function either returns a
value that satisfies its postcondition or raises a
:class:`~feedbacklens.errors.ValidationError` subclass.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from .config import DEFAULT_SETTINGS, Settings
from .errors import (
    EmptyInputError,
    InvalidLabelsError,
    TextTooLongError,
    TextTooShortError,
    ValidationError,
)

# Control characters except tab (\x09), newline (\x0a) and carriage return (\x0d).
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_LABEL_PATTERN = re.compile(r"^[\w][\w &/'\-]*$")


def clean_text(text: object) -> str:
    """Normalise raw user text.

    Precondition:  ``text`` is a ``str``.
    Postcondition: the result is NFC-normalised, has no control characters, no
                   leading/trailing whitespace, no runs of spaces and at most
                   one blank line in a row. It may be empty.
    Raises:        ValidationError if ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValidationError("The input must be text.")
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in ``text`` (>= 0)."""
    return len(text.split())


def validate_text(text: object, settings: Settings = DEFAULT_SETTINGS) -> str:
    """Clean ``text`` and check it is analysable.

    Precondition:  ``text`` is a ``str``.
    Postcondition: returns cleaned text ``t`` with
                   ``settings.min_chars <= len(t) <= settings.max_chars`` that
                   contains at least one letter.
    Raises:        EmptyInputError, TextTooShortError, TextTooLongError or
                   ValidationError; the input is never silently truncated.
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise EmptyInputError()
    if len(cleaned) > settings.max_chars:
        raise TextTooLongError(
            f"The text is too long ({len(cleaned):,} characters). "
            f"The limit is {settings.max_chars:,} characters."
        )
    if len(cleaned) < settings.min_chars:
        raise TextTooShortError(
            f"The text is too short. Please enter at least {settings.min_chars} characters."
        )
    if not any(ch.isalpha() for ch in cleaned):
        raise ValidationError("The text has no words in it. Please enter a sentence.")
    return cleaned


def parse_labels(
    raw: str | Iterable[str], settings: Settings = DEFAULT_SETTINGS
) -> tuple[str, ...]:
    """Turn a comma-separated string (or iterable) into candidate topic labels.

    Precondition:  ``raw`` is a ``str`` or an iterable of ``str``.
    Postcondition: returns between ``settings.min_labels`` and
                   ``settings.max_labels`` labels, each lower-case, non-empty,
                   at most ``settings.max_label_chars`` long, with no
                   duplicates, in first-seen order.
    Raises:        InvalidLabelsError.
    """
    if isinstance(raw, str):
        parts: list[object] = list(raw.replace("\n", ",").split(","))
    else:
        try:
            parts = list(raw)
        except TypeError:
            raise InvalidLabelsError("Topics must be given as a comma-separated list.") from None

    labels: list[str] = []
    for part in parts:
        if not isinstance(part, str):
            raise InvalidLabelsError("Every topic must be text.")
        label = clean_text(part).lower()
        if not label:
            continue
        if len(label) > settings.max_label_chars:
            raise InvalidLabelsError(
                f"The topic '{label[:20]}…' is too long "
                f"(limit: {settings.max_label_chars} characters)."
            )
        if not _LABEL_PATTERN.match(label):
            raise InvalidLabelsError(
                f"The topic '{label}' contains unsupported characters. "
                "Use letters, numbers, spaces and - & / only."
            )
        if label not in labels:
            labels.append(label)

    if len(labels) < settings.min_labels:
        raise InvalidLabelsError(
            f"Please give at least {settings.min_labels} different topics, separated by commas."
        )
    if len(labels) > settings.max_labels:
        raise InvalidLabelsError(
            f"Too many topics ({len(labels)}). The limit is {settings.max_labels}."
        )
    return tuple(labels)


def split_reviews(raw: object, settings: Settings = DEFAULT_SETTINGS) -> list[str]:
    """Split a block of text into individual reviews, one per non-empty line.

    Precondition:  ``raw`` is a ``str``.
    Postcondition: returns between 1 and ``settings.max_batch_size`` non-empty
                   cleaned strings. Individual reviews are *not* validated here,
                   so one bad line cannot reject the whole batch.
    Raises:        EmptyInputError, TextTooLongError or ValidationError.
    """
    cleaned = clean_text(raw)
    reviews = [line for line in cleaned.split("\n") if line]
    if not reviews:
        raise EmptyInputError("Please enter at least one review (one per line).")
    if len(reviews) > settings.max_batch_size:
        raise TextTooLongError(
            f"Too many reviews ({len(reviews)}). The limit is {settings.max_batch_size} per batch."
        )
    return reviews
