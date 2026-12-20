"""
Unit tests for the restructure models in core/models.py (Condition, Level, RunRecord fields).

Run (in folder backend/):
    uv run --locked python -m pytest tests/test_models_levels.py -v
"""

from dataclasses import asdict

from app.core.models import Condition, Level, RunRecord


def test_level_defaults():
    level = Level(name="repetition_test", cases=["d01"])
    assert level.speakers == ["client", "agent"]
    assert level.degrade_speakers == ["client"]
    assert level.repetitions == 1
    assert level.conditions == []


def test_run_record_without_condition_stays_compatible():
    record = RunRecord(
        candidate="mock",
        case_id="c1",
        repetition=1,
        started_at="t",
        runner_wall_time_ms=1.0,
        result=None,
        error=None,
        audio_file=None,
    )
    assert record.condition is None
    assert record.seed is None


def test_condition_is_serialised_with_record():
    cond = Condition(factor="noise", level="moderate", params={"snr_db": 10})
    record = RunRecord(
        candidate="mock",
        case_id="c1",
        repetition=1,
        started_at="t",
        runner_wall_time_ms=1.0,
        result=None,
        error=None,
        audio_file=None,
        condition=cond,
        seed=42,
    )
    assert asdict(record)["condition"]["params"]["snr_db"] == 10
