"""Tests for the HTML rendering in views.py (no Gradio, no models)."""

from __future__ import annotations

import pytest
from conftest import LONG_REVIEW, KeywordSentiment

import views


def test_report_shows_verdict_facts_bars_and_summary(analyzer):
    html = views.render_report(analyzer.analyze(LONG_REVIEW, "delivery, price"))
    assert 'class="fl-verdict fl-positive"' in html
    assert "Positive" in html and "80% confidence" in html
    assert "<dt>Main topic</dt><dd>Delivery</dd>" in html
    assert "<dt>Language</dt><dd>English</dd>" in html
    assert f"{len(LONG_REVIEW.split())} words" in html
    assert html.count('class="fl-bar"') == 3 + 2  # three sentiments, two topics
    assert "Great laptop, slow delivery." in html
    assert views.CPU_NOTE not in html


def test_report_without_summary_shows_the_reason_instead(analyzer):
    html = views.render_report(analyzer.analyze("Fast delivery, great price."))
    assert "<h3>Summary</h3>" not in html
    assert "No summary" in html


def test_cpu_fallback_note_is_added_on_request(analyzer):
    report = analyzer.analyze("Fast delivery, great price.")
    assert views.CPU_NOTE in views.render_report(report, used_cpu_fallback=True)


def test_user_text_is_escaped_everywhere(make_analyzer):
    class EchoSummarizer:
        def summarize(self, text, **kwargs):
            return "<script>alert(1)</script> & more", False

    engine = make_analyzer(summarizer=EchoSummarizer())
    html = views.render_report(engine.analyze(LONG_REVIEW, "price & value, delivery"))
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; more" in html
    assert "Price &amp; value" in html
    error = views.render_error("<b>bad</b>")
    assert "<b>" not in error and "&lt;b&gt;bad&lt;/b&gt;" in error


def test_error_is_an_alert_region():
    html = views.render_error("Please enter some text first.")
    assert 'role="alert"' in html and "Please enter some text first." in html


@pytest.mark.parametrize("value, width", [(-0.5, "0.0%"), (0.256, "25.6%"), (7.0, "100.0%")])
def test_bar_width_is_clamped(value, width):
    assert f"width:{width}" in views._bar("price", value)


def test_batch_summary_and_rows(make_analyzer):
    batch = make_analyzer(sentiment_model=KeywordSentiment()).analyze_batch(
        ["Good phone", "12345", "Terrible battery", "x" * 120 + " words"], "price, delivery"
    )
    html = views.render_batch_summary(batch)
    assert "3 of 4" in html
    assert "1 review could not be analysed" in html
    assert html.count('class="fl-tile"') == 5  # analysed, three sentiments, most discussed
    assert "33%" in html  # one positive, one negative, one neutral out of three

    rows = views.batch_rows(batch)
    assert [row[0] for row in rows] == [1, 2, 3, 4]
    assert rows[0][2:] == ["Positive", "90%", "Price", "Analysed"]
    assert rows[1][2:5] == ["—", "—", "—"] and "no words" in rows[1][5]
    assert rows[3][1].endswith("…") and len(rows[3][1]) == 88


def test_empty_batch_summary_does_not_divide_by_zero(make_analyzer):
    batch = make_analyzer().analyze_batch(["12345", "!!!"])
    html = views.render_batch_summary(batch)
    assert "0 of 2" in html and "2 reviews could not be analysed" in html


def test_placeholder_explains_what_to_do():
    assert "No analysis yet" in views.render_placeholder()
