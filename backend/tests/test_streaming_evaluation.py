"""Evaluation preparation keeps source turn alignment and explicit time units."""

import pytest

from app.benchmark.streaming_evaluation import (
    ReferenceTurn, group_translations_by_turn, segment_metrics_ms,
)
from app.core.models import STTSegment, TranslatedSegment


def segment(identifier, start, duration, text):
    return TranslatedSegment(
        STTSegment(identifier, text, True, start, duration, .5),
        text, "test", .2, 1.5, .1,
    )


def test_fragments_are_joined_by_reference_turn_not_segment():
    a, b, c = segment(1, 0, 1, "Hello"), segment(2, 1, 1, "world."), segment(3, 3, 1, "Goodbye.")
    result = group_translations_by_turn([c, b, a], [
        ReferenceTurn("first", 0, 2, "Hello world."),
        ReferenceTurn("second", 3, 4, "Goodbye."),
        ReferenceTurn("missing", 5, 6, "Missing response"),
    ])
    assert result[0]["translated_transcript"] == "Hello world."
    assert result[0]["segment_ids"] == [1, 2]
    assert result[1]["translated_transcript"] == "Goodbye."
    assert result[2]["translated_transcript"] == ""


def test_crossing_turn_or_missing_timing_is_not_silently_assigned():
    turn = ReferenceTurn("first", 0, 1, "Hello")
    with pytest.raises(ValueError, match="crosses"):
        group_translations_by_turn([segment(1, .5, 1, "Hello")], [turn])
    with pytest.raises(ValueError, match="time spans"):
        group_translations_by_turn([segment(1, None, 1, "Hello")], [turn])


def test_overlapping_reference_turns_are_rejected():
    with pytest.raises(ValueError, match="non-overlapping"):
        group_translations_by_turn([], [ReferenceTurn("a", 0, 2, ""), ReferenceTurn("b", 1, 3, "")])


def test_metrics_use_milliseconds_and_preserve_unavailable_values():
    item = segment(7, 2, 1, "Hello")
    values, = segment_metrics_ms([item])
    assert values == {"segment_id": 7, "source_start_ms": 2000, "source_duration_ms": 1000,
                      "received_at_ms": 500, "queue_wait_ms": 100,
                      "translation_ms": 200, "completed_at_ms": 1500}
    item.source.start_seconds = None
    assert segment_metrics_ms([item])[0]["source_start_ms"] is None


def test_optional_boundary_tolerance_and_missing_flag():
    turns = [ReferenceTurn('a', 0, 1, 'A'), ReferenceTurn('b', 1, 2, 'B')]
    result = group_translations_by_turn([segment(1, 0.1, 0.95, 'A')], turns, tolerance_seconds=0.1)
    assert result[0]['segment_ids'] == [1]
    assert result[0]['missing'] is False
    assert result[1]['missing'] is True
    with pytest.raises(ValueError):
        group_translations_by_turn([segment(1, .5, 1, 'ambiguous')], turns, tolerance_seconds=.6)
    with pytest.raises(ValueError):
        group_translations_by_turn([segment(1, .1, 1.3, 'crosses')], turns, tolerance_seconds=.1)


@pytest.mark.parametrize('tolerance', [-1, float('nan'), float('inf')])
def test_invalid_tolerance_rejected(tolerance):
    with pytest.raises(ValueError):
        group_translations_by_turn([], [], tolerance_seconds=tolerance)


def test_unmeasured_queue_wait_is_unknown():
    item = TranslatedSegment(STTSegment(1, 'Hello', True), 'Hallo', 'fake', .2, .5)
    assert item.queue_wait_seconds is None
    assert segment_metrics_ms([item])[0]['queue_wait_ms'] is None


def test_legacy_models_remain_import_compatible():
    from app.core.models import StageResult, BenchmarkResult
    from app.core.legacy_models import StageResult as LegacyStage, BenchmarkResult as LegacyBenchmark
    from app.core.interfaces import STTCandidate
    from app.core.legacy_interfaces import STTCandidate as LegacySTT
    assert StageResult is LegacyStage
    assert BenchmarkResult is LegacyBenchmark
    assert STTCandidate is LegacySTT
