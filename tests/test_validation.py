"""Unit tests for input validation (no models involved)."""

from __future__ import annotations

import pytest

from feedbacklens import (
    EmptyInputError,
    InvalidLabelsError,
    Settings,
    TextTooLongError,
    TextTooShortError,
    ValidationError,
)
from feedbacklens.validation import clean_text, parse_labels, split_reviews, validate_text


class TestCleanText:
    def test_collapses_whitespace_and_strips(self):
        assert clean_text("  Great \t  phone \n\n\n\n really  ") == "Great phone\n\nreally"

    def test_removes_control_characters(self):
        assert clean_text("good\x00 pro\x07duct\x1b") == "good product"

    def test_normalises_windows_line_endings(self):
        assert clean_text("line one\r\nline two\rline three") == "line one\nline two\nline three"

    @pytest.mark.parametrize("bad", [None, 42, 3.5, ["a review"], b"bytes"])
    def test_rejects_non_string_input(self, bad):
        with pytest.raises(ValidationError):
            clean_text(bad)


class TestValidateText:
    def test_returns_cleaned_text(self):
        assert validate_text("  The battery   is great.  ") == "The battery is great."

    @pytest.mark.parametrize("empty", ["", "   ", "\n\t\n", "\x00\x01"])
    def test_empty_input(self, empty):
        with pytest.raises(EmptyInputError):
            validate_text(empty)

    def test_too_short(self):
        with pytest.raises(TextTooShortError):
            validate_text("ok")

    def test_too_long_is_rejected_not_truncated(self):
        with pytest.raises(TextTooLongError) as excinfo:
            validate_text("word " * 2000)
        assert "5,000" in excinfo.value.user_message

    def test_length_limits_are_inclusive(self):
        settings = Settings(min_chars=3, max_chars=10)
        assert validate_text("abc", settings) == "abc"
        assert validate_text("a" * 10, settings) == "a" * 10
        with pytest.raises(TextTooLongError):
            validate_text("a" * 11, settings)

    @pytest.mark.parametrize("no_words", ["12345", "!!! ???", "100% :) 5/5"])
    def test_text_without_letters(self, no_words):
        with pytest.raises(ValidationError, match="no words"):
            validate_text(no_words)

    def test_accepts_non_latin_letters(self):
        # Validation must not reject other scripts; language is checked separately.
        assert validate_text("یہ بہت اچھا ہے") == "یہ بہت اچھا ہے"


class TestParseLabels:
    def test_parses_comma_separated_string(self):
        assert parse_labels(" Price , Delivery,  Customer Service ") == (
            "price",
            "delivery",
            "customer service",
        )

    def test_accepts_iterables_and_newlines(self):
        assert parse_labels(["Price", "Quality"]) == ("price", "quality")
        assert parse_labels("price\nquality") == ("price", "quality")

    def test_removes_duplicates_and_blanks(self):
        assert parse_labels("price, PRICE, , delivery,") == ("price", "delivery")

    @pytest.mark.parametrize("raw", ["", "price", "price, price", " , , "])
    def test_needs_at_least_two_labels(self, raw):
        with pytest.raises(InvalidLabelsError, match="at least 2"):
            parse_labels(raw)

    def test_too_many_labels(self):
        with pytest.raises(InvalidLabelsError, match="Too many"):
            parse_labels(", ".join(f"topic{i}" for i in range(9)))

    def test_label_too_long(self):
        with pytest.raises(InvalidLabelsError, match="too long"):
            parse_labels(["price", "x" * 41])

    @pytest.mark.parametrize("bad", ["price, <script>", "price, {0.__class__}", "a;b, price"])
    def test_rejects_unsafe_characters(self, bad):
        with pytest.raises(InvalidLabelsError, match="unsupported characters"):
            parse_labels(bad)

    def test_rejects_non_text_labels(self):
        with pytest.raises(InvalidLabelsError):
            parse_labels(["price", 7])
        with pytest.raises(InvalidLabelsError):
            parse_labels(123)


class TestSplitReviews:
    def test_one_review_per_non_empty_line(self):
        assert split_reviews("Good phone\n\n  Bad battery  \n") == ["Good phone", "Bad battery"]

    def test_empty_batch(self):
        with pytest.raises(EmptyInputError):
            split_reviews(" \n \n")

    def test_batch_size_limit(self):
        with pytest.raises(TextTooLongError, match="Too many reviews"):
            split_reviews("\n".join(["fine"] * 26))


class TestSettings:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_chars": 0},
            {"min_chars": 10, "max_chars": 5},
            {"min_labels": 5, "max_labels": 2},
            {"max_batch_size": 0},
            {"language_confidence_threshold": 1.5},
            {"summary_min_new_tokens": 50, "summary_max_new_tokens": 50},
            {"supported_languages": ()},
        ],
    )
    def test_invalid_settings_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            Settings(**kwargs)
