"""Tests for the interface glue in app.py (no real models, no browser)."""

from __future__ import annotations

import pytest
from conftest import LONG_REVIEW

pytest.importorskip("gradio")
import app
from views import CPU_NOTE


@pytest.fixture
def fake_app(monkeypatch, make_analyzer):
    """app.py wired to fake models, behaving as it does off ZeroGPU."""
    engine = make_analyzer()
    monkeypatch.setattr(app, "analyzer", engine)
    monkeypatch.setattr(app, "cpu_analyzer", engine)
    monkeypatch.setattr(app, "USE_GPU", False)
    return app


def test_single_review_renders_a_result(fake_app):
    html = fake_app.analyze_single(LONG_REVIEW, "price, delivery", True)
    assert 'class="fl-verdict fl-positive"' in html
    assert "Great laptop, slow delivery." in html
    assert CPU_NOTE not in html and 'role="alert"' not in html


@pytest.mark.parametrize(
    ("text", "topics", "fragment"),
    [
        ("", "price, delivery", "enter some text"),
        ("12345", "price, delivery", "no words"),
        ("A fine product.", "price", "at least 2"),
    ],
)
def test_invalid_input_replaces_the_result_with_the_reason(fake_app, text, topics, fragment):
    html = fake_app.analyze_single(text, topics, True)
    assert 'role="alert"' in html and fragment in html
    assert "fl-verdict" not in html  # no stale result is shown next to the error


def test_falls_back_to_cpu_when_no_gpu_can_be_had(fake_app, monkeypatch):
    def no_gpu(*args):
        raise RuntimeError("You have exceeded your ZeroGPU runs limit")

    monkeypatch.setattr(app, "USE_GPU", True)
    monkeypatch.setattr(app, "_single_on_gpu", no_gpu)
    monkeypatch.setattr(app, "_batch_on_gpu", no_gpu)

    html = app.analyze_single("The product is great.", "price, delivery", True)
    assert "fl-positive" in html and CPU_NOTE in html

    summary, rows = app.analyze_many("Good phone\nGood laptop", "price, delivery")
    assert len(rows) == 2 and "2 of 2" in summary and CPU_NOTE in summary


def test_gpu_result_is_used_when_available(fake_app, monkeypatch):
    calls = []

    def on_gpu(text, labels, include_summary):
        calls.append(text)
        return app._run_single(app.analyzer, text, labels, include_summary)

    monkeypatch.setattr(app, "USE_GPU", True)
    monkeypatch.setattr(app, "_single_on_gpu", on_gpu)
    html = app.analyze_single("The product is great.", "price, delivery", True)
    assert calls == ["The product is great."]
    assert CPU_NOTE not in html


def test_batch_reports_bad_rows_without_stopping(fake_app):
    summary, rows = fake_app.analyze_many("Good phone\n12345\nGood laptop", "price, delivery")
    assert [row[-1] == "Analysed" for row in rows] == [True, False, True]
    assert "2 of 3" in summary and "1 review could not be analysed" in summary


def test_batch_validation_errors_are_shown(fake_app):
    summary, rows = fake_app.analyze_many("", "price, delivery")
    assert "at least one review" in summary and rows == []
    summary, rows = fake_app.analyze_many("\n".join(["ok then"] * 26), "a, b")
    assert "Too many reviews" in summary and rows == []


def test_stylesheet_and_theme_are_loaded():
    assert ".fl-result" in app.CSS and app.THEME is not None


def test_json_api_returns_plain_data(fake_app):
    import json

    answer = fake_app.api_analyze(LONG_REVIEW, "price, delivery", True)
    assert answer["ok"] is True and answer["error"] is None and answer["used_cpu"] is False
    result = answer["result"]
    assert result["sentiment"]["label"] == "positive"
    assert [t["label"] for t in result["topics"]] == ["price", "delivery"]
    assert result["summary"]["text"] == "Great laptop, slow delivery."
    assert result["words"] == len(LONG_REVIEW.split())
    assert json.loads(json.dumps(answer)) == answer  # JSON round trip loses nothing


def test_json_api_reports_errors_as_data(fake_app):
    answer = fake_app.api_analyze("", "price, delivery", True)
    assert answer == {
        "ok": False,
        "error": "Please enter some text first.",
        "used_cpu": False,
        "result": None,
    }
    assert fake_app.api_analyze_batch("", "price, delivery")["ok"] is False


def test_json_batch_api(fake_app):
    answer = fake_app.api_analyze_batch("Good phone\n12345\nGood laptop", "price, delivery")
    result = answer["result"]
    assert (result["total"], result["succeeded"], result["failed"]) == (3, 2, 1)
    assert result["items"][1]["report"] is None and "no words" in result["items"][1]["error"]
    assert result["items"][0]["report"]["sentiment"]["label"] == "positive"


def test_default_mode_runs_on_the_cpu_and_never_asks_for_a_gpu(fake_app, monkeypatch):
    def must_not_be_called(*args):
        raise AssertionError("the GPU path was used in CPU mode")

    monkeypatch.setattr(app, "_single_on_gpu", must_not_be_called)
    monkeypatch.setattr(app, "_batch_on_gpu", must_not_be_called)
    html = app.analyze_single("The product is great.", "price, delivery", True)
    assert "fl-positive" in html and CPU_NOTE not in html
    summary, rows = app.analyze_many("Good phone", "price, delivery")
    assert len(rows) == 1 and CPU_NOTE not in summary
