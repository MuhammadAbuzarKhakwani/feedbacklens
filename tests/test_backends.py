"""Unit tests for the model backends that need no real model or network."""

from __future__ import annotations

import sys
import types

import pytest
from conftest import FakeClassifier, FakeSummarizer, FakeZeroShot

from feedbacklens import ModelLoadError
from feedbacklens.backends import (
    HFSummarizer,
    HFTextClassifier,
    HFZeroShotClassifier,
    Summarizer,
    TextClassifier,
    ZeroShotClassifier,
    resolve_device,
    tidy_spacing,
)


@pytest.mark.parametrize("bad_id", ["", "   ", None, 42])
def test_model_id_must_be_a_non_empty_string(bad_id):
    with pytest.raises(ValueError):
        HFTextClassifier(bad_id)


def test_hypothesis_template_needs_a_placeholder():
    with pytest.raises(ValueError):
        HFZeroShotClassifier("some/model", hypothesis_template="This is about a topic.")


def test_models_are_not_loaded_until_needed():
    assert HFSummarizer("some/model").is_loaded is False


def test_tidy_spacing_fixes_space_before_punctuation():
    raw = " The battery lasts for days .  Delivery was slow , sadly ! "
    assert tidy_spacing(raw) == "The battery lasts for days. Delivery was slow, sadly!"


def test_explicit_device_is_respected():
    assert resolve_device("cpu") == "cpu"


def test_load_failure_becomes_model_load_error(monkeypatch):
    """A missing model, no network or a corrupt download must surface as ModelLoadError."""

    def explode(*args, **kwargs):
        raise OSError("model not found on the Hub")

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=explode)
    fake.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=explode)
    monkeypatch.setitem(sys.modules, "transformers", fake)

    backend = HFTextClassifier("does-not/exist")
    with pytest.raises(ModelLoadError) as excinfo:
        backend.load()
    assert backend.is_loaded is False
    assert "Hub" not in excinfo.value.user_message  # internals stay in the log


def test_fakes_and_real_backends_share_the_same_interfaces():
    assert isinstance(FakeClassifier({}), TextClassifier)
    assert isinstance(FakeZeroShot(), ZeroShotClassifier)
    assert isinstance(FakeSummarizer(), Summarizer)
    assert isinstance(HFTextClassifier("some/model"), TextClassifier)
    assert isinstance(HFZeroShotClassifier("some/model"), ZeroShotClassifier)
    assert isinstance(HFSummarizer("some/model"), Summarizer)


def test_every_default_model_is_pinned_to_a_full_commit_hash():
    from feedbacklens import build_default_analyzer, config

    analyzer = build_default_analyzer(device="cpu")
    backends = (
        analyzer._sentiment_model,
        analyzer._topic_model,
        analyzer._summarizer,
        analyzer._language_model,
    )
    for backend in backends:
        assert backend.revision == config.MODEL_REVISIONS[backend.model_id]
        assert len(backend.revision) == 40
        assert all(ch in "0123456789abcdef" for ch in backend.revision)


def test_pinned_revision_is_passed_to_the_loader(monkeypatch):
    seen = []

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    def record(model_id, revision=None):
        seen.append((model_id, revision))
        return FakeModel()

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=record)
    fake.AutoModelForSeq2SeqLM = types.SimpleNamespace(from_pretrained=record)
    monkeypatch.setitem(sys.modules, "transformers", fake)

    backend = HFSummarizer("some/model", device="cpu", revision="a" * 40)
    backend.load()
    assert backend.is_loaded
    assert seen == [("some/model", "a" * 40)] * 2
