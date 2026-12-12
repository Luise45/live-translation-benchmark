"""Segment metrics use milliseconds and keep unknown values."""

from app.benchmark.cascade_metrics import segment_metrics_ms
from app.core.models import STTSegment, TranslatedSegment


def segment(identifier, start, duration, text):
    return TranslatedSegment(
        STTSegment(identifier, text, True, start, duration, 0.5),
        text,
        "test",
        0.2,
        1.5,
        0.1,
    )


def test_metrics_use_milliseconds_and_preserve_unavailable_values():
    item = segment(7, 2, 1, "Hello")
    (values,) = segment_metrics_ms([item])
    assert values == {
        "segment_id": 7,
        "source_start_ms": 2000,
        "source_duration_ms": 1000,
        "received_at_ms": 500,
        "queue_wait_ms": 100,
        "translation_ms": 200,
        "completed_at_ms": 1500,
    }
    item.source.start_seconds = None
    assert segment_metrics_ms([item])[0]["source_start_ms"] is None


def test_unmeasured_queue_wait_is_unknown():
    item = TranslatedSegment(STTSegment(1, "Hello", True), "Hallo", "fake", 0.2, 0.5)
    assert item.queue_wait_seconds is None
    assert segment_metrics_ms([item])[0]["queue_wait_ms"] is None
