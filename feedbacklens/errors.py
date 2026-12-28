"""Exception hierarchy for Feedback Insight.

Every error the SCD logic can raise on purpose derives from
:class:`FeedbackLensError`, so a caller (the UI, a script, a test) needs a
single ``except`` clause to handle all expected failures.

Each error carries a ``user_message``: a short sentence that is safe to show to
an end user. It never contains stack traces, file paths or model internals.
"""

from __future__ import annotations


class FeedbackLensError(Exception):
    """Base class for every expected Feedback Insight failure."""

    default_message = "Something went wrong while analysing the text."

    def __init__(self, user_message: str | None = None) -> None:
        self.user_message = user_message or self.default_message
        super().__init__(self.user_message)


# --- Input problems (the user can fix these) ---------------------------------


class ValidationError(FeedbackLensError):
    """The input does not satisfy a precondition of the requested operation."""

    default_message = "The input is not valid."


class EmptyInputError(ValidationError):
    default_message = "Please enter some text first."


class TextTooShortError(ValidationError):
    default_message = "The text is too short to analyse."


class TextTooLongError(ValidationError):
    default_message = "The text is too long."


class InvalidLabelsError(ValidationError):
    default_message = "The topic list is not valid."


class UnsupportedLanguageError(ValidationError):
    default_message = "This language is not supported. Please enter English text."


# --- Model problems (the user cannot fix these) -------------------------------


class ModelError(FeedbackLensError):
    """A Hugging Face model could not be loaded or did not behave as specified."""

    default_message = "The AI model is unavailable right now. Please try again shortly."


class ModelLoadError(ModelError):
    default_message = "The AI model could not be loaded. Please try again shortly."


class ModelInferenceError(ModelError):
    default_message = "The AI model failed while processing this text. Please try again."
