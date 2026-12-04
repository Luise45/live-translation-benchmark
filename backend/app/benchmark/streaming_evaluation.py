"""Prepare streaming measurements and reference-aligned turns for evaluation."""

from dataclasses import dataclass
import math

from app.core.models import TranslatedSegment


def segment_metrics_ms(segments: list[TranslatedSegment]) -> list[dict]:
    """Export one millisecond-based view without renaming legacy seconds fields.

    Source start/duration refer to the audio timeline. Received/completed times
    are relative to the run clock; processing/queue values are durations.
    """
    return [
        {
            "segment_id": item.source.segment_id,
            "source_start_ms": item.source.start_seconds * 1000 if item.source.start_seconds is not None else None,
            "source_duration_ms": item.source.duration_seconds * 1000 if item.source.duration_seconds is not None else None,
            "received_at_ms": item.source.received_at_seconds * 1000,
            "queue_wait_ms": item.queue_wait_seconds * 1000,
            "translation_ms": item.translation_seconds * 1000,
            "completed_at_ms": item.completed_at_seconds * 1000,
        }
        for item in segments
    ]


@dataclass(frozen=True)
class ReferenceTurn:
    turn_id: str
    start_seconds: float
    end_seconds: float
    reference_translation: str


def group_translations_by_turn(
    segments: list[TranslatedSegment], turns: list[ReferenceTurn],
) -> list[dict]:
    """Join fragments before scoring against annotated reference turns.

    Turn boundaries must be supplied, not inferred from speech_final. Reject
    segments spanning a boundary: assigning their entire translation to one
    side would silently corrupt evaluation. No scoring model is called here.
    """
    ordered_turns = sorted(turns, key=lambda turn: turn.start_seconds)
    seen_ids = set()
    previous_end = -math.inf
    for turn in ordered_turns:
        if (not turn.turn_id or turn.turn_id in seen_ids
                or not math.isfinite(turn.start_seconds) or not math.isfinite(turn.end_seconds)
                or turn.start_seconds < 0 or turn.end_seconds <= turn.start_seconds
                or turn.start_seconds < previous_end):
            raise ValueError("Reference turns require unique IDs and non-overlapping finite time spans.")
        seen_ids.add(turn.turn_id)
        previous_end = turn.end_seconds
    groups = {turn.turn_id: [] for turn in ordered_turns}
    segment_ids = set()
    for item in segments:
        start, duration = item.source.start_seconds, item.source.duration_seconds
        if (start is None or duration is None or not math.isfinite(start)
                or not math.isfinite(duration) or start < 0 or duration <= 0
                or item.source.segment_id in segment_ids):
            raise ValueError("Segments require unique IDs and positive, finite source time spans.")
        segment_ids.add(item.source.segment_id)
        matches = [turn for turn in ordered_turns
                   if turn.start_seconds <= start < turn.end_seconds
                   and start + duration <= turn.end_seconds + 1e-9]
        if len(matches) != 1:
            raise ValueError(f"Segment {item.source.segment_id} is outside or crosses a reference turn.")
        groups[matches[0].turn_id].append(item)
    results = []
    for turn in ordered_turns:
        items = sorted(groups[turn.turn_id], key=lambda item: item.source.start_seconds)
        results.append({
            "turn_id": turn.turn_id,
            "segment_ids": [item.source.segment_id for item in items],
            "source_transcript": " ".join(item.source.text for item in items),
            "translated_transcript": " ".join(item.text for item in items),
            "reference_translation": turn.reference_translation,
        })
    return results
