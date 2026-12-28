"""FeedbackLens user interface (Gradio).

This file contains presentation code only: it collects input, calls
:class:`feedbacklens.FeedbackAnalyzer` and formats the result objects. All SCD
logic, validation and model handling live in the ``feedbacklens`` package.
"""

from __future__ import annotations

import logging
import os

import gradio as gr

from feedbacklens import (
    DEFAULT_SETTINGS,
    DEFAULT_TOPICS,
    AnalysisReport,
    BatchReport,
    FeedbackLensError,
    build_default_analyzer,
    config,
)
from feedbacklens.validation import parse_labels, split_reviews, validate_text

try:  # Hugging Face ZeroGPU: borrow a GPU only while a request is running.
    import spaces

    gpu = spaces.GPU(duration=30)
except ImportError:  # running locally or in CI: plain CPU, decorator does nothing

    def gpu(fn):
        return fn


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("feedbacklens.app")

# On ZeroGPU the models must be placed on "cuda" at start-up; elsewhere auto-detect.
ON_ZEROGPU = bool(os.environ.get("SPACES_ZERO_GPU"))
analyzer = build_default_analyzer(device="cuda" if ON_ZEROGPU else None)
# ZeroGPU gives each visitor a small daily GPU allowance. A second copy of the
# models on the CPU keeps the app working (more slowly) once that is used up.
cpu_analyzer = build_default_analyzer(device="cpu") if ON_ZEROGPU else analyzer
CPU_NOTE = "Ran on the CPU because no GPU was available, so this took a little longer."

LIMITS = DEFAULT_SETTINGS
TOPICS_TEXT = ", ".join(DEFAULT_TOPICS)
SENTIMENT_ICON = {"positive": "🟢", "neutral": "🟡", "negative": "🔴"}

EXAMPLES = [
    [
        "I ordered the wireless headphones two weeks ago. The sound quality is honestly "
        "amazing for the price and the battery lasts for days. However, the delivery was "
        "a mess: the courier missed two delivery slots and the box arrived dented. When I "
        "contacted support they apologised straight away and refunded the shipping fee, "
        "which I appreciated. I would buy from this shop again, but I hope they change "
        "their courier.",
        TOPICS_TEXT,
        True,
    ],
    ["Absolutely terrible. The app crashes every time I try to log in.", TOPICS_TEXT, True],
    [
        "The course content was fine, nothing special. Lectures started on time.",
        "teaching quality, course content, facilities, assessment",
        True,
    ],
    ["Ce produit est vraiment excellent, je le recommande à tout le monde.", TOPICS_TEXT, True],
]

BATCH_EXAMPLE = "\n".join(
    [
        "Great laptop, the screen is gorgeous and it is very fast.",
        "Delivery took three weeks and nobody answered my emails.",
        "It works. Does what it says on the box.",
        "Way too expensive for what you get.",
        "Support solved my problem in five minutes, brilliant service!",
    ]
)


# ------------------------------------------------------------- formatting


def format_details(report: AnalysisReport) -> str:
    """Render the secondary facts of a report as Markdown."""
    s, lang = report.sentiment, report.language
    lines = [
        f"### {SENTIMENT_ICON.get(s.label, '⚪')} {s.label.capitalize()} "
        f"({s.confidence:.0%} confident)",
        f"**Main topic:** {report.topics.top_label}  ",
        f"**Language:** {lang.name} ({lang.confidence:.0%})  ",
    ]
    if report.summary:
        sm = report.summary
        lines.append(
            f"**Summary length:** {sm.summary_words} words, down from {sm.original_words} "
            f"({sm.compression:.0%} shorter)"
        )
    lines += [f"\n> ℹ️ {note}" for note in report.notes]
    return "\n".join(lines)


def format_batch(batch: BatchReport) -> tuple[list[list], dict[str, float], str]:
    """Turn a batch report into table rows, a sentiment share and a Markdown overview."""
    rows = []
    for item in batch.items:
        preview = item.text if len(item.text) <= 90 else item.text[:87] + "…"
        if item.report:
            s = item.report.sentiment
            rows.append([item.index, preview, s.label, f"{s.confidence:.0%}",
                         item.report.topics.top_label, "ok"])  # fmt: skip
        else:
            rows.append([item.index, preview, "—", "—", "—", item.error])

    total = batch.succeeded
    share = {k: v / total for k, v in batch.sentiment_counts.items()} if total else {}
    overview = [f"**{batch.succeeded} of {len(batch.items)} reviews analysed.**"]
    if batch.failed:
        overview.append(f"{batch.failed} could not be analysed (see the Status column).")
    if batch.topic_counts:
        topics = sorted(batch.topic_counts.items(), key=lambda pair: pair[1], reverse=True)
        overview.append(
            "**Most discussed topics:** "
            + ", ".join(f"{topic} ({count})" for topic, count in topics)
        )
    return rows, share, "\n\n".join(overview)


# ----------------------------------------------------------------- handlers


UNEXPECTED = "Unexpected error. Please try again."


def format_error(message: str) -> str:
    return f"### ⚠️ {message}"


# Each ``_run_*`` helper returns ``(result, error_message)`` instead of raising,
# so an error crosses the GPU worker boundary as plain data.


def _run_single(engine, text: str, labels: tuple[str, ...], include_summary: bool):
    try:
        return engine.analyze(text, labels, include_summary=include_summary), None
    except FeedbackLensError as exc:
        return None, exc.user_message
    except Exception:  # last line of defence: never show a stack trace
        logger.exception("Unexpected error during analysis")
        return None, UNEXPECTED


def _run_batch(engine, reviews: list[str], labels: tuple[str, ...]):
    try:
        return engine.analyze_batch(reviews, labels), None
    except FeedbackLensError as exc:
        return None, exc.user_message
    except Exception:
        logger.exception("Unexpected error during batch analysis")
        return None, UNEXPECTED


@gpu
def _single_on_gpu(text: str, labels: tuple[str, ...], include_summary: bool):
    return _run_single(analyzer, text, labels, include_summary)


@gpu
def _batch_on_gpu(reviews: list[str], labels: tuple[str, ...]):
    return _run_batch(analyzer, reviews, labels)


def with_cpu_fallback(on_gpu, on_cpu, *args):
    """Try the GPU first; if none can be had (quota used up, queue full), use the CPU.

    Returns ``(result, error_message, used_cpu_fallback)``.
    """
    if ON_ZEROGPU:
        try:
            return (*on_gpu(*args), False)
        except Exception as exc:  # raised by the ZeroGPU scheduler, not by our code
            logger.warning("GPU unavailable (%s); falling back to CPU", type(exc).__name__)
        return (*on_cpu(cpu_analyzer, *args), True)
    return (*on_cpu(analyzer, *args), False)


def analyze_single(text: str, topics: str, include_summary: bool):
    """Validate first (instant, no GPU), then run the models."""
    try:
        cleaned = validate_text(text)
        labels = parse_labels(topics)
    except FeedbackLensError as exc:
        return None, None, "", format_error(exc.user_message)
    report, error, on_cpu = with_cpu_fallback(
        _single_on_gpu, _run_single, cleaned, labels, bool(include_summary)
    )
    if error:
        return None, None, "", format_error(error)
    summary = report.summary.summary if report.summary else ""
    details = format_details(report) + (f"\n\n> ℹ️ {CPU_NOTE}" if on_cpu else "")
    return report.sentiment.scores, report.topics.scores, summary, details


def analyze_many(reviews: str, topics: str):
    try:
        texts = split_reviews(reviews)
        labels = parse_labels(topics)
    except FeedbackLensError as exc:
        return [], None, format_error(exc.user_message)
    batch, error, on_cpu = with_cpu_fallback(_batch_on_gpu, _run_batch, texts, labels)
    if error:
        return [], None, format_error(error)
    rows, share, overview = format_batch(batch)
    return rows, share, overview + (f"\n\n> ℹ️ {CPU_NOTE}" if on_cpu else "")


# ----------------------------------------------------------------------- UI

ABOUT = f"""
### How it works
FeedbackLens runs four pre-built Hugging Face models on your text:

| Step | SCD technique | Model |
|---|---|---|
| 1 | Language identification (input check) | `{config.LANGUAGE_MODEL}` |
| 2 | **Sentiment analysis** | `{config.SENTIMENT_MODEL}` |
| 3 | **Zero-shot topic classification** | `{config.TOPIC_MODEL}` |
| 4 | **Abstractive summarisation** | `{config.SUMMARY_MODEL}` |

### Limits
- English text only; other languages are detected and politely refused.
- {LIMITS.min_chars}–{LIMITS.max_chars:,} characters per review, up to
  {LIMITS.max_batch_size} reviews per batch, {LIMITS.min_labels}–{LIMITS.max_labels} topics.
- Summaries are written for texts of {LIMITS.min_summary_words}+ words.
- Model output can be wrong. Treat it as a helper, not as a final judgement.

No text is stored: each request is processed in memory and discarded.
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="FeedbackLens") as demo:
        gr.Markdown(
            "# 🔍 FeedbackLens\n"
            "Understand customer feedback in seconds: **sentiment**, **topics** and a "
            "**summary**, powered by open Hugging Face models."
        )
        with gr.Tab("Single review"):
            with gr.Row():
                with gr.Column(scale=5):
                    text = gr.Textbox(
                        label="Feedback text (English)",
                        placeholder="Paste a review, comment or support message…",
                        lines=9,
                        max_length=DEFAULT_SETTINGS.max_chars + 500,
                    )
                    topics = gr.Textbox(
                        label="Topics to look for (comma-separated)",
                        value=TOPICS_TEXT,
                        info="Any topics you like: the classifier needs no training.",
                    )
                    want_summary = gr.Checkbox(label="Write a summary", value=True)
                    with gr.Row():
                        run = gr.Button("Analyse", variant="primary")
                        gr.ClearButton([text], value="Clear")
                with gr.Column(scale=4):
                    details = gr.Markdown("Results will appear here.")
                    sentiment = gr.Label(label="Sentiment", num_top_classes=3)
                    topic_scores = gr.Label(label="Topics")
                    summary = gr.Textbox(label="Summary", lines=4, interactive=False)
            outputs = [sentiment, topic_scores, summary, details]
            run.click(analyze_single, [text, topics, want_summary], outputs)
            text.submit(analyze_single, [text, topics, want_summary], outputs)
            gr.Examples(
                EXAMPLES,
                [text, topics, want_summary],
                label="Examples (the last one shows the unsupported-language check)",
            )

        with gr.Tab("Batch of reviews"):
            reviews = gr.Textbox(
                label=f"Reviews, one per line (max {DEFAULT_SETTINGS.max_batch_size})",
                lines=8,
                value=BATCH_EXAMPLE,
            )
            batch_topics = gr.Textbox(label="Topics (comma-separated)", value=TOPICS_TEXT)
            run_batch = gr.Button("Analyse all", variant="primary")
            overview = gr.Markdown()
            with gr.Row():
                share = gr.Label(label="Sentiment share", scale=1)
                table = gr.Dataframe(
                    headers=["#", "Review", "Sentiment", "Confidence", "Main topic", "Status"],
                    interactive=False,
                    wrap=True,
                    scale=3,
                )
            run_batch.click(analyze_many, [reviews, batch_topics], [table, share, overview])

        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    return demo


demo = build_demo()

if __name__ == "__main__":
    try:
        analyzer.warm_up()  # load models before the first visitor arrives
        cpu_analyzer.warm_up()  # no-op when it is the same analyzer
    except FeedbackLensError:
        logger.error("Models could not be pre-loaded; they will be retried on first use.")
    demo.queue(max_size=20).launch(
        theme=gr.themes.Soft(primary_hue="indigo"),
        server_name=os.environ.get("GRADIO_SERVER_NAME"),
    )
