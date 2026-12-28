"""Model backends: the only module that touches PyTorch / Transformers.

The analyzer depends on the three small :class:`typing.Protocol` interfaces
below, not on Hugging Face directly. That keeps the SCD logic testable with
fakes (no downloads, no GPU) and lets a model be swapped without touching the
analyzer or the UI.

``torch`` and ``transformers`` are imported lazily inside ``load()`` so that
importing this package (for example in unit tests) stays fast.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any, Protocol, runtime_checkable

from .errors import ModelInferenceError, ModelLoadError

logger = logging.getLogger(__name__)


@runtime_checkable
class TextClassifier(Protocol):
    """Maps a text to a probability for each of the model's fixed labels."""

    def predict(self, text: str) -> dict[str, float]:
        """Pre: ``text`` is non-empty. Post: non-empty ``{label: probability}`` summing to ~1."""
        ...


@runtime_checkable
class ZeroShotClassifier(Protocol):
    """Scores a text against labels that were not known at training time."""

    def predict(self, text: str, labels: tuple[str, ...]) -> dict[str, float]:
        """Pre: ``text`` non-empty, ``labels`` non-empty. Post: one score in [0, 1] per label."""
        ...


@runtime_checkable
class Summarizer(Protocol):
    """Produces a shorter version of a text."""

    def summarize(
        self, text: str, *, max_new_tokens: int, min_new_tokens: int
    ) -> tuple[str, bool]:
        """Pre: ``text`` non-empty, ``0 < min_new_tokens < max_new_tokens``.

        Post: returns ``(summary, truncated)`` where ``truncated`` says whether
        the input exceeded the model's context window and was cut.
        """
        ...


_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([.,;:!?])")


def tidy_spacing(text: str) -> str:
    """Remove the stray space some models emit before punctuation ("days ." -> "days.")."""
    return _SPACE_BEFORE_PUNCTUATION.sub(r"\1", " ".join(text.split()))


def resolve_device(preferred: str | None = None) -> str:
    """Return ``preferred`` if given, otherwise ``"cuda"`` when available, else ``"cpu"``."""
    if preferred:
        return preferred
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch missing or broken
        return "cpu"


class _HFModel:
    """Shared lazy, thread-safe loading for a Hugging Face model + tokenizer.

    Invariant: after ``load()`` returns, ``_model`` and ``_tokenizer`` are both
    set and the model is in eval mode on ``device``; before that both are None.
    """

    _auto_class_name = "AutoModel"

    def __init__(
        self, model_id: str, device: str | None = None, revision: str | None = None
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        self.model_id = model_id
        self.device = device
        self.revision = revision  # exact commit to load; None means the latest
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Download (first run only) and initialise the model. Idempotent.

        Raises: ModelLoadError if the model cannot be fetched or initialised.
        """
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            try:
                import transformers

                auto_class = getattr(transformers, self._auto_class_name)
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    self.model_id, revision=self.revision
                )
                model = auto_class.from_pretrained(self.model_id, revision=self.revision)
                self.device = resolve_device(self.device)
                model.to(self.device)
                model.eval()
            except Exception as exc:
                logger.exception("Could not load model %s", self.model_id)
                raise ModelLoadError() from exc
            self._tokenizer, self._model = tokenizer, model
            logger.info("Loaded %s on %s", self.model_id, self.device)

    def _max_input_tokens(self, fallback: int = 512) -> int:
        """Largest input the model accepts, guarding against sentinel 'infinite' values."""
        limit = getattr(self._tokenizer, "model_max_length", fallback)
        return limit if isinstance(limit, int) and 0 < limit <= 4096 else fallback


class HFTextClassifier(_HFModel):
    """Sequence-classification model with a fixed label set (sentiment, language, ...)."""

    _auto_class_name = "AutoModelForSequenceClassification"

    def predict(self, text: str) -> dict[str, float]:
        import torch

        self.load()
        try:
            inputs = self._tokenizer(
                text, return_tensors="pt", truncation=True, max_length=self._max_input_tokens()
            ).to(self.device)
            with torch.inference_mode():
                probabilities = self._model(**inputs).logits[0].softmax(dim=-1).tolist()
            id2label = self._model.config.id2label
            return {str(id2label[i]).lower(): float(p) for i, p in enumerate(probabilities)}
        except Exception as exc:
            logger.exception("Inference failed for %s", self.model_id)
            raise ModelInferenceError() from exc


class HFZeroShotClassifier(_HFModel):
    """Zero-shot classification through natural language inference (NLI).

    Each label is turned into a hypothesis ("This feedback is about price.") and
    the model judges whether the text entails it. Labels are scored
    independently, so a text can be about several topics at once.
    """

    _auto_class_name = "AutoModelForSequenceClassification"

    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        revision: str | None = None,
        hypothesis_template: str = "This feedback is about {}.",
    ) -> None:
        super().__init__(model_id, device, revision)
        if "{}" not in hypothesis_template:
            raise ValueError("hypothesis_template must contain '{}'")
        self.hypothesis_template = hypothesis_template

    def _entailment_index(self) -> int:
        for index, name in self._model.config.id2label.items():
            if str(name).lower() == "entailment":
                return int(index)
        raise ModelInferenceError()  # not an NLI model

    def predict(self, text: str, labels: tuple[str, ...]) -> dict[str, float]:
        import torch

        self.load()
        try:
            hypotheses = [self.hypothesis_template.format(label) for label in labels]
            inputs = self._tokenizer(
                [text] * len(labels),
                hypotheses,
                return_tensors="pt",
                padding=True,
                truncation="only_first",
                max_length=self._max_input_tokens(),
            ).to(self.device)
            with torch.inference_mode():
                probabilities = self._model(**inputs).logits.softmax(dim=-1)
            entailment = probabilities[:, self._entailment_index()].tolist()
            return {label: float(score) for label, score in zip(labels, entailment, strict=True)}
        except ModelInferenceError:
            raise
        except Exception as exc:
            logger.exception("Inference failed for %s", self.model_id)
            raise ModelInferenceError() from exc


class HFSummarizer(_HFModel):
    """Abstractive summarisation with an encoder-decoder (seq2seq) model."""

    _auto_class_name = "AutoModelForSeq2SeqLM"

    def summarize(
        self, text: str, *, max_new_tokens: int, min_new_tokens: int
    ) -> tuple[str, bool]:
        import torch

        self.load()
        try:
            limit = self._max_input_tokens(fallback=1024)
            token_count = len(self._tokenizer(text, truncation=False)["input_ids"])
            inputs = self._tokenizer(
                text, return_tensors="pt", truncation=True, max_length=limit
            ).to(self.device)
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=min_new_tokens,
                    num_beams=4,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            summary = self._tokenizer.decode(output[0], skip_special_tokens=True)
            return tidy_spacing(summary), token_count > limit
        except Exception as exc:
            logger.exception("Inference failed for %s", self.model_id)
            raise ModelInferenceError() from exc
