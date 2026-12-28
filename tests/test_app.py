"""Tests for the interface glue in app.py (no real models, no browser)."""

from __future__ import annotations

import pytest
from conftest import LONG_REVIEW

pytest.importorskip("gradio")
import app


@pytest.fixture
def fake_app(monkeypatch, make_analyzer):
    """app.py wired to fake models, behaving as it does off ZeroGPU."""
    engine = make_analyzer()
    monkeypatch.setattr(app, "analyzer", engine)
    monkeypatch.setattr(app, "cpu_analyzer", engine)
    monkeypatch.setattr(app, "ON_ZEROGPU", False)
    return app


def test_single_review_returns_scores_summary_and_details(fake_app):
    outputs = fake_app.analyze_single(LONG_REVIEW, "price, delivery", True)
    sentiment, topics, summary, details = outputs
    assert max(sentiment, key=sentiment.get) == "positive"
    assert set(topics) == {"price", "delivery"}
    assert summary == "Great laptop, slow delivery."
    assert "Positive" in details and "English" in details and "CPU" not in details


@pytest.mark.parametrize(
    ("text", "topics", "fragment"),
    [
        ("", "price, delivery", "enter some text"),
        ("12345", "price, delivery", "no words"),
        ("A fine product.", "price", "at least 2"),
    ],
)
def test_invalid_input_clears_results_and_shows_the_reason(fake_app, text, topics, fragment):
    sentiment, topic_scores, summary, details = fake_app.analyze_single(text, topics, True)
    assert (sentiment, topic_scores, summary) == (None, None, "")
    assert fragment in details


def test_falls_back_to_cpu_when_no_gpu_can_be_had(fake_app, monkeypatch):
    def no_gpu(*args):
        raise RuntimeError("You have exceeded your ZeroGPU runs limit")

    monkeypatch.setattr(app, "ON_ZEROGPU", True)
    monkeypatch.setattr(app, "_single_on_gpu", no_gpu)
    monkeypatch.setattr(app, "_batch_on_gpu", no_gpu)

    sentiment, _, _, details = app.analyze_single("The product is great.", "price, delivery", True)
    assert max(sentiment, key=sentiment.get) == "positive"
    assert app.CPU_NOTE in details

    rows, share, overview = app.analyze_many("Good phone\nGood laptop", "price, delivery")
    assert len(rows) == 2 and share == {"positive": 1.0}
    assert app.CPU_NOTE in overview


def test_gpu_result_is_used_when_available(fake_app, monkeypatch):
    calls = []

    def on_gpu(text, labels, include_summary):
        calls.append(text)
        return app._run_single(app.analyzer, text, labels, include_summary)

    monkeypatch.setattr(app, "ON_ZEROGPU", True)
    monkeypatch.setattr(app, "_single_on_gpu", on_gpu)
    *_, details = app.analyze_single("The product is great.", "price, delivery", True)
    assert calls == ["The product is great."]
    assert app.CPU_NOTE not in details


def test_batch_reports_bad_rows_without_stopping(fake_app):
    reviews = "Good phone\n12345\nGood laptop"
    rows, share, overview = fake_app.analyze_many(reviews, "price, delivery")
    assert [row[-1] == "ok" for row in rows] == [True, False, True]
    assert "2 of 3" in overview and "1 could not" in overview
    assert share == {"positive": 1.0}


def test_batch_validation_errors_are_shown(fake_app):
    assert "at least one review" in fake_app.analyze_many("", "price, delivery")[2]
    assert "Too many reviews" in fake_app.analyze_many("\n".join(["ok then"] * 26), "a, b")[2]
