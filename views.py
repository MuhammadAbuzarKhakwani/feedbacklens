"""HTML rendering for the user interface.

Pure functions that turn result objects into HTML strings. They import neither
Gradio nor any model code, so they can be unit tested on their own. Every value
that originates from user input is passed through :func:`html.escape`.
"""

from __future__ import annotations

from html import escape

from feedbacklens import AnalysisReport, BatchReport
from feedbacklens.validation import count_words

SENTIMENT_ORDER = ("positive", "neutral", "negative")
CPU_NOTE = "Ran on the CPU because no GPU was available, so this took a little longer."


def _percent(value: float) -> str:
    return f"{round(value * 100)}%"


def _bar(label: str, value: float, tone: str = "accent") -> str:
    """One labelled horizontal bar. ``value`` is clamped to [0, 1]."""
    value = min(1.0, max(0.0, value))
    return (
        '<div class="fl-bar">'
        f'<span class="fl-bar-label">{escape(label)}</span>'
        f'<span class="fl-bar-track"><span class="fl-bar-fill fl-{escape(tone)}" '
        f'style="width:{value * 100:.1f}%"></span></span>'
        f'<span class="fl-bar-value">{_percent(value)}</span>'
        "</div>"
    )


def _tone(label: str) -> str:
    """CSS tone for a sentiment label; unknown labels get the neutral accent colour."""
    return label if label in SENTIMENT_ORDER else "accent"


def _notes(notes: list[str]) -> str:
    return "".join(f'<p class="fl-note">{escape(note)}</p>' for note in notes)


def render_placeholder() -> str:
    """Shown in the result panel before the first analysis.

    Postcondition: a constant, self-contained HTML fragment with no user data.
    """
    return (
        '<div class="fl-empty">'
        '<p class="fl-empty-title">No analysis yet</p>'
        "<p>Paste a review on the left and press Analyse, or pick one of the examples.</p>"
        "</div>"
    )


def render_error(message: str) -> str:
    """Render an error message.

    Precondition:  ``message`` is a str (it may contain user input).
    Postcondition: the message is HTML-escaped and wrapped in a ``role="alert"``
                   region; no other markup from ``message`` survives.
    """
    return (
        '<div class="fl-alert" role="alert">'
        '<p class="fl-alert-title">This text could not be analysed</p>'
        f"<p>{escape(message)}</p>"
        "</div>"
    )


def render_report(report: AnalysisReport, used_cpu_fallback: bool = False) -> str:
    """Render one analysis: verdict, key facts, score bars and the summary.

    Precondition:  ``report`` satisfies the invariants of :class:`AnalysisReport`.
    Postcondition: one HTML fragment with one bar per sentiment score and per
                   topic; a Summary section exactly when ``report.summary`` is
                   set; every user-derived string HTML-escaped.
    """
    sentiment = report.sentiment
    tone = sentiment.label if sentiment.label in SENTIMENT_ORDER else "neutral"
    words = count_words(report.text)

    facts = [
        ("Main topic", report.topics.top_label.capitalize()),
        ("Language", report.language.name),
        ("Length", f"{words} word{'s' if words != 1 else ''}"),
    ]
    facts_html = "".join(
        f"<div><dt>{escape(name)}</dt><dd>{escape(value)}</dd></div>" for name, value in facts
    )

    ordered = [name for name in SENTIMENT_ORDER if name in sentiment.scores]
    ordered += [name for name in sentiment.scores if name not in ordered]
    sentiment_bars = "".join(
        _bar(name.capitalize(), sentiment.scores[name], _tone(name))
        for name in ordered
    )
    topic_bars = "".join(_bar(label.capitalize(), score) for label, score in report.topics.ranked)

    summary_html = ""
    if report.summary:
        s = report.summary
        summary_html = (
            '<section class="fl-section"><h3>Summary</h3>'
            f'<p class="fl-summary">{escape(s.summary)}</p>'
            f'<p class="fl-meta">{s.summary_words} words, down from {s.original_words} '
            f"({_percent(s.compression)} shorter)</p></section>"
        )

    notes = list(report.notes) + ([CPU_NOTE] if used_cpu_fallback else [])
    return (
        '<div class="fl-result">'
        f'<div class="fl-verdict fl-{tone}"><span class="fl-dot"></span><div>'
        f'<p class="fl-verdict-label">{escape(sentiment.label.capitalize())}</p>'
        f'<p class="fl-verdict-sub">{_percent(sentiment.confidence)} confidence</p>'
        "</div></div>"
        f'<dl class="fl-facts">{facts_html}</dl>'
        f'<section class="fl-section"><h3>Sentiment</h3>{sentiment_bars}</section>'
        f'<section class="fl-section"><h3>Topics</h3>{topic_bars}</section>'
        f"{summary_html}{_notes(notes)}"
        "</div>"
    )


def render_batch_summary(batch: BatchReport, used_cpu_fallback: bool = False) -> str:
    """Headline numbers for a batch: how many analysed, sentiment split, top topic.

    Precondition:  ``batch`` satisfies the invariants of :class:`BatchReport`.
    Postcondition: sentiment shares are fractions of the *successful* reviews
                   (0% each when none succeeded, never a division by zero).
    """
    total = batch.succeeded
    tiles = [("Analysed", f"{batch.succeeded} of {len(batch.items)}", "accent")]
    for name in SENTIMENT_ORDER:
        share = batch.sentiment_counts.get(name, 0) / total if total else 0.0
        tiles.append((name.capitalize(), _percent(share), name))
    if batch.topic_counts:
        top_topic = max(batch.topic_counts.items(), key=lambda pair: pair[1])[0]
        tiles.append(("Most discussed", top_topic.capitalize(), "accent"))
    tiles_html = "".join(
        f'<div class="fl-tile"><p class="fl-tile-label">'
        f'<span class="fl-dot fl-{tone}"></span>{escape(label)}</p>'
        f'<p class="fl-tile-value">{escape(value)}</p></div>'
        for label, value, tone in tiles
    )
    notes = []
    if batch.failed:
        plural = "s" if batch.failed != 1 else ""
        notes.append(
            f"{batch.failed} review{plural} could not be analysed. "
            "The reason is in the Status column."
        )
    if used_cpu_fallback:
        notes.append(CPU_NOTE)
    return f'<div class="fl-result"><div class="fl-tiles">{tiles_html}</div>{_notes(notes)}</div>'


def batch_rows(batch: BatchReport) -> list[list]:
    """Table rows for a batch.

    Postcondition: exactly one row per review, in input order, each with six
                   cells; previews are at most 88 characters; a failed review
                   carries its error message in the last cell.
    """
    rows = []
    for item in batch.items:
        preview = item.text if len(item.text) <= 90 else item.text[:87] + "…"
        if item.report:
            s = item.report.sentiment
            rows.append([item.index, preview, s.label.capitalize(), _percent(s.confidence),
                         item.report.topics.top_label.capitalize(), "Analysed"])  # fmt: skip
        else:
            rows.append([item.index, preview, "—", "—", "—", item.error])
    return rows
