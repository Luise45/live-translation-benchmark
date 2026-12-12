"""Export cascade segment measurements in milliseconds."""

from app.core.models import TranslatedSegment


def segment_metrics_ms(segments: list[TranslatedSegment]) -> list[dict]:
    """Convert the seconds-based segment fields to milliseconds.

    Source start/duration refer to the audio timeline. Received/completed times
    are relative to the run clock; processing/queue values are durations.
    """
    return [
        {
            "segment_id": item.source.segment_id,
            "source_start_ms": item.source.start_seconds * 1000
            if item.source.start_seconds is not None
            else None,
            "source_duration_ms": item.source.duration_seconds * 1000
            if item.source.duration_seconds is not None
            else None,
            "received_at_ms": item.source.received_at_seconds * 1000,
            "queue_wait_ms": item.queue_wait_seconds * 1000
            if item.queue_wait_seconds is not None
            else None,
            "translation_ms": item.translation_seconds * 1000,
            "completed_at_ms": item.completed_at_seconds * 1000,
        }
        for item in segments
    ]
