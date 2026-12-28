"""Feedback Insight user interface (Gradio).

This file contains presentation code only: it collects input, calls
:class:`feedbacklens.FeedbackAnalyzer` and formats the result objects. All SCD
logic, validation and model handling live in the ``feedbacklens`` package.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import gradio as gr

from feedbacklens import (
    DEFAULT_SETTINGS,
    DEFAULT_TOPICS,
    FeedbackLensError,
    build_default_analyzer,
    config,
)
from feedbacklens.serialize import batch_to_dict, report_to_dict
from feedbacklens.validation import parse_labels, split_reviews, validate_text
from views import (
    batch_rows,
    render_batch_summary,
    render_error,
    render_placeholder,
    render_report,
)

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
# Where the models run on the free ZeroGPU tier. A GPU has to be queued for on
# every request, and that wait was measured at up to 30 seconds, while these
# small models answer in 1 to 4 seconds on the CPU. So the CPU is the default.
# Set FEEDBACK_USE_GPU=1 to try the GPU first (with the CPU as the fallback).
USE_GPU = ON_ZEROGPU and os.environ.get("FEEDBACK_USE_GPU") == "1"
cpu_analyzer = build_default_analyzer(device="cpu" if ON_ZEROGPU else None)
analyzer = build_default_analyzer(device="cuda") if USE_GPU else cpu_analyzer

LIMITS = DEFAULT_SETTINGS
TOPICS_TEXT = ", ".join(DEFAULT_TOPICS)
REPO_URL = "https://github.com/MuhammadAbuzarKhakwani/feedbacklens"
CSS = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
BATCH_HEADERS = ["#", "Review", "Sentiment", "Confidence", "Main topic", "Status"]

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
EXAMPLE_LABELS = ["Mixed product review", "App complaint", "Course feedback", "French text"]

BATCH_EXAMPLE = "\n".join(
    [
        "Great laptop, the screen is gorgeous and it is very fast.",
        "Delivery took three weeks and nobody answered my emails.",
        "It works. Does what it says on the box.",
        "Way too expensive for what you get.",
        "Support solved my problem in five minutes, brilliant service!",
    ]
)


# ----------------------------------------------------------------- handlers


UNEXPECTED = "Unexpected error. Please try again."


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
    """Run a request on the CPU, or on the GPU first when ``USE_GPU`` is set.

    Precondition:  ``on_gpu(*args)`` and ``on_cpu(engine, *args)`` both return
                   ``(result, error_message)`` and do not raise for ordinary
                   failures.
    Postcondition: returns ``(result, error_message, used_cpu_fallback)``; the
                   flag is True only when the GPU was tried and could not be had
                   (quota used up, queue full), never in the default CPU mode.
    """
    if USE_GPU:
        try:
            return (*on_gpu(*args), False)
        except Exception as exc:  # raised by the ZeroGPU scheduler, not by our code
            logger.warning("GPU unavailable (%s); falling back to CPU", type(exc).__name__)
        return (*on_cpu(cpu_analyzer, *args), True)
    return (*on_cpu(cpu_analyzer, *args), False)


def _single(text: str, topics: str, include_summary: bool):
    """Validate first (instant, no GPU), then run the models.

    Returns ``(report, error_message, used_cpu_fallback)``.
    """
    try:
        cleaned = validate_text(text)
        labels = parse_labels(topics)
    except FeedbackLensError as exc:
        return None, exc.user_message, False
    return with_cpu_fallback(_single_on_gpu, _run_single, cleaned, labels, bool(include_summary))


def _batch(reviews: str, topics: str):
    try:
        texts = split_reviews(reviews)
        labels = parse_labels(topics)
    except FeedbackLensError as exc:
        return None, exc.user_message, False
    return with_cpu_fallback(_batch_on_gpu, _run_batch, texts, labels)


# Handlers for the Gradio page: they return HTML.


def analyze_single(text: str, topics: str, include_summary: bool) -> str:
    """Handler for the Analyse button.

    Precondition:  none; any input is accepted and validated here.
    Postcondition: returns one HTML fragment, either a rendered report or an
                   error alert. Never raises and never returns a stale result.
    """
    report, error, on_cpu = _single(text, topics, include_summary)
    return render_error(error) if error else render_report(report, on_cpu)


def analyze_many(reviews: str, topics: str) -> tuple[str, list[list]]:
    """Returns ``(summary HTML, table rows)`` for a batch of reviews."""
    batch, error, on_cpu = _batch(reviews, topics)
    if error:
        return render_error(error), []
    return render_batch_summary(batch, on_cpu), batch_rows(batch)


# JSON endpoints for other clients (for example the React front end). Both
# always answer with ``{"ok": bool, "error": str | None, "used_cpu": bool, "result": ...}``.


def api_analyze(text: str, topics: str = TOPICS_TEXT, include_summary: bool = True) -> dict:
    """JSON endpoint ``/analyze``.

    Precondition:  none; any input is accepted and validated here.
    Postcondition: the envelope described above, with ``result`` set exactly
                   when ``ok`` is true. Never raises.
    """
    report, error, on_cpu = _single(text, topics, include_summary)
    result = None if error else report_to_dict(report)
    return {"ok": error is None, "error": error, "used_cpu": on_cpu, "result": result}


def api_analyze_batch(reviews: str, topics: str = TOPICS_TEXT) -> dict:
    """JSON endpoint ``/analyze_batch``: one review per line. Same contract as ``api_analyze``."""
    batch, error, on_cpu = _batch(reviews, topics)
    result = None if error else batch_to_dict(batch)
    return {"ok": error is None, "error": error, "used_cpu": on_cpu, "result": result}


# ----------------------------------------------------------------------- UI

HEADER = f"""
<header class="fl-header">
  <div>
    <h1>Feedback Insight</h1>
    <p>Find out how customers feel, what they are talking about, and the short version
       of what they said.</p>
  </div>
  <nav>
    <a href="{REPO_URL}" target="_blank" rel="noopener">Source code</a>
  </nav>
</header>
"""

ABOUT = f"""
### How it works

Each review passes through four pre-built Hugging Face models.

| Step | Technique | Model |
|---|---|---|
| 1 | Language identification (input check) | `{config.LANGUAGE_MODEL}` |
| 2 | Sentiment analysis | `{config.SENTIMENT_MODEL}` |
| 3 | Zero-shot topic classification | `{config.TOPIC_MODEL}` |
| 4 | Abstractive summarisation | `{config.SUMMARY_MODEL}` |

### Limits

- English text only. Other languages are detected and refused.
- {LIMITS.min_chars} to {LIMITS.max_chars:,} characters per review, up to
  {LIMITS.max_batch_size} reviews per batch, and {LIMITS.min_labels} to {LIMITS.max_labels} topics.
- Summaries are written for texts of {LIMITS.min_summary_words} words or more.
- Models make mistakes. Treat the output as a helper, not as a final judgement.

### Privacy

No text is stored. Each request is processed in memory and discarded.
"""

FOOTER = (
    '<p class="fl-footer">Built for the SE321L Software Construction and Development lab. '
    "Models are open and run on Hugging Face Spaces.</p>"
)

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="*neutral_50",
    block_border_width="1px",
    block_shadow="none",
    block_label_text_weight="600",
    block_label_text_size="*text_sm",
    block_label_background_fill="transparent",
    block_label_border_width="0px",
    input_background_fill="white",
    button_primary_background_fill="*neutral_900",
    button_primary_background_fill_hover="*neutral_700",
    button_primary_text_color="white",
    button_primary_background_fill_dark="*neutral_100",
    button_primary_background_fill_hover_dark="white",
    button_primary_text_color_dark="*neutral_900",
    button_large_text_weight="600",
)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Feedback Insight") as demo:
        gr.HTML(HEADER, padding=False)
        with gr.Tab("Single review"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    text = gr.Textbox(
                        label="Feedback",
                        placeholder="Paste a review, comment or support message in English",
                        lines=10,
                        max_length=LIMITS.max_chars + 500,
                    )
                    topics = gr.Textbox(
                        label="Topics to look for",
                        value=TOPICS_TEXT,
                        info="Separate topics with commas. Use any topics you like.",
                    )
                    want_summary = gr.Checkbox(label="Include a summary", value=True)
                    with gr.Row():
                        run = gr.Button("Analyse", variant="primary", scale=3)
                        clear = gr.Button("Clear", variant="secondary", scale=1)
                    example_slot = gr.Column()
                with gr.Column(scale=4):
                    result = gr.HTML(render_placeholder(), elem_classes="fl-panel", padding=False)
            inputs = [text, topics, want_summary]
            # Clicking an example fills the form and runs the analysis in one step, so a
            # quick "example, then Analyse" can never submit a form that is still empty.
            with example_slot:
                gr.Examples(
                    EXAMPLES,
                    inputs,
                    outputs=result,
                    fn=analyze_single,
                    run_on_click=True,
                    cache_examples=False,
                    example_labels=EXAMPLE_LABELS,
                    label="Try an example",
                )
            run.click(analyze_single, inputs, result)
            text.submit(analyze_single, inputs, result)
            clear.click(lambda: ("", render_placeholder()), None, [text, result])

        with gr.Tab("Batch"):
            reviews = gr.Textbox(
                label="Reviews",
                info=f"One review per line, up to {LIMITS.max_batch_size}.",
                lines=8,
                value=BATCH_EXAMPLE,
            )
            batch_topics = gr.Textbox(label="Topics to look for", value=TOPICS_TEXT)
            run_batch = gr.Button("Analyse all", variant="primary")
            batch_summary = gr.HTML(padding=False)
            table = gr.Dataframe(
                headers=BATCH_HEADERS,
                column_widths=["5%", "45%", "12%", "12%", "14%", "12%"],
                interactive=False,
                wrap=True,
                label="Results",
                elem_classes="fl-table",
            )
            run_batch.click(analyze_many, [reviews, batch_topics], [batch_summary, table])

        with gr.Tab("About"):
            gr.Markdown(ABOUT, elem_classes="fl-about")
        gr.HTML(FOOTER, padding=False)
        gr.api(api_analyze, api_name="analyze")
        gr.api(api_analyze_batch, api_name="analyze_batch")
    return demo


demo = build_demo()

if __name__ == "__main__":
    try:
        cpu_analyzer.warm_up()  # load models before the first visitor arrives
        analyzer.warm_up()  # the GPU copy; a no-op in the default CPU mode
    except FeedbackLensError:
        logger.error("Models could not be pre-loaded; they will be retried on first use.")
    demo.queue(max_size=20).launch(
        theme=THEME,
        css=CSS,
        server_name=os.environ.get("GRADIO_SERVER_NAME"),
    )
