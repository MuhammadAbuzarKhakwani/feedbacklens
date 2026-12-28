"""Plain-data (JSON-ready) views of the result objects, for API clients.

Pure functions: no models, no UI. The output contains only str, int, float,
bool, None, list and dict, so it can be sent as JSON unchanged.
"""

from __future__ import annotations

from typing import Any

from .results import AnalysisReport, BatchReport
from .validation import count_words


def report_to_dict(report: AnalysisReport) -> dict[str, Any]:
    """Postcondition: ``topics`` keeps the ranked order; ``summary`` is None when absent."""
    summary = report.summary
    return {
        "text": report.text,
        "words": count_words(report.text),
        "language": {
            "code": report.language.code,
            "name": report.language.name,
            "confidence": report.language.confidence,
        },
        "sentiment": {
            "label": report.sentiment.label,
            "confidence": report.sentiment.confidence,
            "scores": dict(report.sentiment.scores),
        },
        "topics": [{"label": label, "score": score} for label, score in report.topics.ranked],
        "summary": None
        if summary is None
        else {
            "text": summary.summary,
            "original_words": summary.original_words,
            "summary_words": summary.summary_words,
            "compression": summary.compression,
            "truncated": summary.truncated,
        },
        "notes": list(report.notes),
    }


def batch_to_dict(batch: BatchReport) -> dict[str, Any]:
    """Postcondition: one entry per review in input order, each with ``report`` or ``error``."""
    return {
        "total": len(batch.items),
        "succeeded": batch.succeeded,
        "failed": batch.failed,
        "sentiment_counts": dict(batch.sentiment_counts),
        "topic_counts": dict(batch.topic_counts),
        "items": [
            {
                "index": item.index,
                "text": item.text,
                "error": item.error,
                "report": report_to_dict(item.report) if item.report else None,
            }
            for item in batch.items
        ],
    }
