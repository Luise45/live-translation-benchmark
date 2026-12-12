"""Run summary per direction without provider calls."""

import json

import pytest

from app.benchmark.runner import _append_record, run_benchmark
from app.benchmark.summarize_run import _stats, summarize
from app.core.models import BenchmarkCase, BenchmarkConfig, CandidateResult, RunRecord


def result(ttfa):
    return CandidateResult(
        provider="p",
        architecture="cascade",
        source_language="en",
        target_language="de",
        source_transcript="Hi",
        translated_transcript="Hallo",
        translated_audio=None,
        time_to_first_audio_ms=ttfa,
        total_processing_time_ms=100.0,
        candidate="c",
        model="m",
        input_audio_duration_s=1.0,
        output_audio_duration_s=None,
        output_sample_rate=None,
        cost_usd=None,
        metadata={"skipped_segments": [{"segment_id": 1}]},
    )


def test_summary_groups_by_direction_and_counts_failures(tmp_path):
    cases = [
        BenchmarkCase(
            "d1_t01", tmp_path / "a.wav", "en", "de", tags={"speaker": "client"}
        ),
        BenchmarkCase(
            "d1_t02", tmp_path / "b.wav", "de", "en", tags={"speaker": "agent"}
        ),
        BenchmarkCase(
            "d1_t03", tmp_path / "c.wav", "en", "de", tags={"speaker": "client"}
        ),
    ]
    (tmp_path / "cases.json").write_text(
        json.dumps(
            [
                {
                    "id": c.id,
                    "source_language": c.source_language,
                    "target_language": c.target_language,
                    "tags": c.tags,
                }
                for c in cases
            ]
        )
    )
    records = [
        RunRecord("c", "d1_t01", 1, "t", 1.0, result(400.0), None, None),
        RunRecord("c", "d1_t02", 1, "t", 1.0, result(600.0), None, None),
        RunRecord("c", "d1_t03", 1, "t", 1.0, None, "RuntimeError: x", None),
    ]
    for record in records:
        _append_record(record, tmp_path)

    summary = {row["direction"]: row for row in summarize(tmp_path)}

    assert summary["en->de"]["speakers"] == ["client"]
    assert summary["en->de"]["runs"] == 2
    assert summary["en->de"]["failed"] == 1
    assert summary["en->de"]["time_to_first_audio_ms"] == {
        "median": 400.0,
        "p95": 400.0,
    }
    assert summary["de->en"]["speakers"] == ["agent"]
    assert summary["de->en"]["skipped_segments"] == 1


def test_runner_stores_case_directions(tmp_path):
    case = BenchmarkCase(
        "d1_t01",
        tmp_path / "a.wav",
        "en",
        "de",
        reference="Hallo",
        tags={"speaker": "client", "dialogue_id": "d1"},
    )
    run_benchmark(BenchmarkConfig(candidates=[], cases=[case], output_dir=tmp_path))
    (run_dir,) = tmp_path.iterdir()
    saved = json.loads((run_dir / "cases.json").read_text(encoding="utf-8"))
    assert saved[0]["id"] == "d1_t01"
    assert saved[0]["source_language"] == "en" and saved[0]["target_language"] == "de"
    assert saved[0]["tags"]["speaker"] == "client"


def test_stats_report_median_and_p95():
    assert _stats([]) == {"median": None, "p95": None}
    assert _stats([float(v) for v in range(1, 21)]) == {
        "median": 10.5,
        "p95": pytest.approx(19.05),
    }
