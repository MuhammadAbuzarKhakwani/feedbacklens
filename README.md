---
title: Feedback Insight
emoji: 🔍
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Sentiment, topics and summaries for customer feedback
models:
  - cardiffnlp/twitter-roberta-base-sentiment-latest
  - MoritzLaurer/deberta-v3-base-zeroshot-v2.0
  - sshleifer/distilbart-cnn-12-6
  - papluca/xlm-roberta-base-language-detection
tags:
  - sentiment-analysis
  - zero-shot-classification
  - summarization
---

# Feedback Insight

A sentiment analysis system for reviews and feedback. Paste a review (or a batch of
reviews) and Feedback Insight tells you how the writer feels, what they are talking about,
and gives you a short summary.

The code package, the repository and the links keep the project's working name,
`feedbacklens`.

Built for the SE321L Software Construction & Development open-ended lab (Option B:
interactive application on Hugging Face Spaces).

## What it does

| SCD technique | Pre-built Hugging Face model | Licence |
|---|---|---|
| Sentiment analysis (positive / neutral / negative) | `cardiffnlp/twitter-roberta-base-sentiment-latest` | CC-BY-4.0 |
| Zero-shot topic classification (your own topics, no training) | `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` | MIT |
| Abstractive summarisation | `sshleifer/distilbart-cnn-12-6` | Apache-2.0 |
| Language identification (used to reject unsupported languages) | `papluca/xlm-roberta-base-language-detection` | MIT |

Everything used is free: open models, the free Hugging Face Spaces tier, GitHub and
GitHub Actions.

## Project structure

```
app.py                    Gradio user interface (presentation only)
views.py                  HTML rendering of results (pure functions, unit tested)
style.css                 Interface styles for light and dark mode
feedbacklens/             SCD logic, no UI code
  analyzer.py             FeedbackAnalyzer: the public API, with pre/postconditions
  backends.py             Model interfaces + Hugging Face implementations
  validation.py           Input cleaning and validation (pure functions)
  results.py              Immutable result dataclasses
  errors.py               Exception hierarchy with user-safe messages
  config.py               Model names and limits
web/                      React front end (Vite, Motion, React Bits) that calls the JSON API
tests/                    PyTest unit tests (fake models, run in a few seconds)
scripts/live_check.py     Black-box acceptance test of a running instance (36 checks)
.github/workflows/ci.yml  Lint + tests on every push, then deploy to the Space
```

The UI depends on the logic; the logic never imports Gradio. The analyzer depends on
small interfaces (`TextClassifier`, `ZeroShotClassifier`, `Summarizer`), so the tests
inject fake models and need no downloads.

## Two interfaces, one backend

- Gradio app: https://huggingface.co/spaces/Johnthedon/feedbacklens
- React app: https://muhammadabuzarkhakwani.github.io/feedbacklens/

The Gradio app is the main interface and also serves a small JSON API (`/analyze` and
`/analyze_batch`). The React app in `web/` is a second interface built on that API, using
[Motion](https://motion.dev) for transitions and four light [React Bits](https://reactbits.dev)
components (CountUp, SpotlightCard, BlurText, ShinyText). No WebGL backgrounds are used, so
it stays fast, and all motion is switched off for visitors who ask for reduced motion.

```bash
cd web
npm install
npm run dev        # http://localhost:5173, talks to the live Space by default
npm test           # API client tests
npm run build      # production build in web/dist
```

## Run it locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt
python app.py                     # first start downloads about 3 GB of models
```

## Tests and lint

```bash
pytest --cov          # unit tests with coverage
ruff check .          # lint, including security rules (flake8-bandit)
```

GitHub Actions also runs five end-to-end tests against the real models on every push.

To check a running instance from the outside, through its public API:

```bash
python scripts/live_check.py                      # the deployed Space
python scripts/live_check.py http://127.0.0.1:7860
```

To run them yourself (slow, downloads about 3 GB of models):

```bash
set RUN_INTEGRATION=1 && pytest -m integration      # PowerShell: $env:RUN_INTEGRATION=1
```

## Input validation and error handling

| Situation | Behaviour |
|---|---|
| Empty or whitespace-only text | `EmptyInputError`: "Please enter some text first." |
| Text with no letters (`12345`, `!!!`) | `ValidationError` |
| Text over 5,000 characters | `TextTooLongError` (never silently cut) |
| Text under 40 words, summary requested | Summary skipped with an explanatory note |
| Input longer than the summariser's context window | Summarised, flagged as partial |
| Non-English text | `UnsupportedLanguageError` naming the detected language |
| Fewer than 2 / more than 8 topics, odd characters in topics | `InvalidLabelsError` |
| Model cannot be downloaded or loaded | `ModelLoadError` |
| Upstream model repository changes | No effect: every model is pinned to an exact commit |
| Model crashes or returns malformed output | `ModelInferenceError`, details logged, not shown |
| One bad review inside a batch | Reported on its own row; the rest still run |

## Deployment

The app runs as a Gradio Space on Hugging Face ZeroGPU hardware (free for personal
accounts). The models run on the CPU by default, about 1 to 4 seconds per
review; setting `FEEDBACK_USE_GPU=1` on the Space switches to GPU first with CPU fallback. `ci.yml` syncs `main` to the Space after the unit tests and the real-model
tests pass. It uses two
repository settings on GitHub:

- variable `HF_SPACE_ID`, for example `your-username/feedbacklens`
- secret `HF_TOKEN`, a fine-grained Hugging Face token with write access to that Space only

No token or key is stored in the code.

## Licence

MIT for this code. The models keep their own licences (see the table above).
