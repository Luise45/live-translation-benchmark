"""Unit tests for the reliability check, with hand-made records (no API calls)."""

import pytest

from app.benchmark.performance_checks.reliability import _first_attempt


def _record(status, **changes):
    """One record as written to results.jsonl, reduced to the fields we need."""
    record = {
        "case_id": "d01_t01",
        "status": status,
        "attempts": 1,
        "audio_file": "audio/test.wav",
    }
    return {**record, **changes}


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (_record("SUCCESS"), "success"),
        (_record("FAILED", audio_file=None), "failed"),
        # success only after a retry: the first attempt failed
        (_record("SUCCESS", attempts=2), "failed"),
        # no output audio
        (_record("SUCCESS", audio_file=None), "failed"),
        # not the candidate's fault
        (_record("UNSUPPORTED", audio_file=None), "not_eligible"),
        (_record("BENCHMARK_ERROR", audio_file=None), "not_eligible"),
    ],
)
def test_first_attempt(record, expected):
    assert _first_attempt(record) == expected


def test_record_without_status_raises_clear_error():
    with pytest.raises(ValueError, match="no status"):
        _first_attempt(_record(None))
