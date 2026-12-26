import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from app.benchmark.performance_checks.evaluate_run import load_results, main, score_run
from app.benchmark.runner import run_benchmark
from app.core.models import BenchmarkCase, BenchmarkConfig


def test_load_results_keeps_success_and_failure_in_order(tmp_path):
    success = {
        "candidate": "cascade_aws",
        "case_id": "turn_1",
        "repetition": 1,
        "error": None,
        "result": {"time_to_first_audio_ms": 2750},
    }
    failure = {
        "candidate": "cascade_aws",
        "case_id": "turn_1",
        "repetition": 2,
        "error": "TimeoutError",
        "result": None,
    }
    (tmp_path / "results.jsonl").write_text(
        f"{json.dumps(success)}\n\n{json.dumps(failure)}\n", encoding="utf-8"
    )

    assert load_results(tmp_path) == [success, failure]


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("{", "invalid JSON"),
        ("[]", "expected a JSON object"),
        ("{}", "missing candidate"),
    ],
)
def test_load_results_reports_invalid_line(tmp_path, line, reason):
    (tmp_path / "results.jsonl").write_text(
        f'{{"candidate": "cascade_aws"}}\n{line}\n', encoding="utf-8"
    )

    with pytest.raises(ValueError, match=rf"results\.jsonl:2: {reason}"):
        load_results(tmp_path)


def test_load_results_rejects_empty_file(tmp_path):
    (tmp_path / "results.jsonl").write_text("\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no benchmark records"):
        load_results(tmp_path)


def _record(candidate, case_id, ttfa_ms, condition=None):
    return {
        "candidate": candidate,
        "case_id": case_id,
        "repetition": 1,
        "condition": condition,
        "error": None,
        "audio_file": f"audio/{candidate}__{case_id}.wav",
        "result": {
            "source_language": "de",
            "target_language": "en",
            "time_to_first_audio_ms": ttfa_ms,
        },
    }


def _write_run(run_dir, cases, records):
    (run_dir / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    (run_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records), encoding="utf-8"
    )


def test_score_run_checks_coverage_per_candidate(tmp_path):
    cases = [{"id": "turn_1"}, {"id": "turn_2"}]
    records = [
        _record("cascade_aws", "turn_1", 2750),
        _record("openai_s2s", "turn_1", 1000),
        _record("cascade_aws", "turn_2", 2750),
    ]
    _write_run(tmp_path, cases, records)

    report = score_run(tmp_path, checks=["latency"], metadata_paths=[])
    aws = report["candidates"]["cascade_aws"]
    openai = report["candidates"]["openai_s2s"]

    complete = aws["conditions"][0]
    assert complete["missing_case_ids"] == []
    assert complete["latency"]["status"] == "VALID"
    assert complete["latency"]["conversational_latency"] == 75
    assert aws["overall_score"] is None
    assert "conversational_latency" not in aws["missing_criteria"]

    incomplete = openai["conditions"][0]
    assert incomplete["missing_case_ids"] == ["turn_2"]
    assert incomplete["latency"]["status"] == "INSUFFICIENT_DATA"
    assert incomplete["latency"]["conversational_latency"] is None
    assert openai["overall_score"] is None
    assert "conversational_latency" in openai["missing_criteria"]


def test_score_run_separates_conditions_and_detects_missing_group(tmp_path):
    noise = {"factor": "noise", "level": "moderate", "params": {"snr_db": 10}}
    narrowband = {"factor": "narrowband", "level": "8k", "params": {}}
    level = {"conditions": [noise, narrowband], "degrade_speakers": ["client"]}
    (tmp_path / "level.json").write_text(json.dumps(level), encoding="utf-8")
    cases = [
        {"id": "turn_1", "tags": {"speaker": "client"}},
        {"id": "turn_2", "tags": {"speaker": "agent"}},
    ]
    records = [
        _record("cascade_aws", "turn_1", 5000, noise),
        _record("cascade_aws", "turn_2", 2000),
    ]
    _write_run(tmp_path, cases, records)

    report = score_run(tmp_path, checks=["latency"], metadata_paths=[])
    groups = report["candidates"]["cascade_aws"]["conditions"]
    by_factor = {
        group["condition"]["factor"] if group["condition"] else "original": group
        for group in groups
    }

    assert by_factor["noise"]["latency"]["conversational_latency"] == 0
    assert by_factor["original"]["latency"]["conversational_latency"] == 100
    assert by_factor["narrowband"]["missing_case_ids"] == ["turn_1"]
    assert by_factor["narrowband"]["latency"]["conversational_latency"] is None


@pytest.mark.parametrize(
    ("check", "reason"),
    [("unknown", "Unknown checks"), ("wer", "Only checks")],
)
def test_score_run_rejects_unavailable_checks(tmp_path, check, reason):
    with pytest.raises(ValueError, match=reason):
        score_run(tmp_path, checks=[check], metadata_paths=[])


def test_cli_prints_json_without_changing_run(tmp_path, monkeypatch, capsys):
    _write_run(
        tmp_path,
        [{"id": "turn_1"}],
        [_record("cascade_aws", "turn_1", 2750)],
    )
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    monkeypatch.setattr(sys, "argv", ["evaluate_run", str(tmp_path)])

    main()

    output = capsys.readouterr()
    report = json.loads(output.out)
    candidate = report["candidates"]["cascade_aws"]
    assert candidate["conditions"][0]["latency"]["conversational_latency"] == 75
    assert candidate["overall_score"] is None
    assert output.err == ""
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_cli_reports_missing_results_on_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluate_run", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        main()

    output = capsys.readouterr()
    assert exc.value.code == 2
    assert "results.jsonl" in output.err
    assert "Traceback" not in output.err
    assert output.out == ""


def test_evaluate_cli_reads_saved_mock_run(tmp_path):
    input_wav = tmp_path / "turn_1.wav"
    with wave.open(str(input_wav), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b"\x00\x00" * 2400)

    config = BenchmarkConfig(
        candidates=["mock_s2s"],
        cases=[BenchmarkCase("turn_1", input_wav, "de", "en")],
        output_dir=tmp_path / "runs",
    )
    records = run_benchmark(config)
    assert len(records) == 1
    assert records[0].error is None

    (run_dir,) = config.output_dir.iterdir()
    input_wav.unlink()

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.benchmark.performance_checks.evaluate_run",
            str(run_dir),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr

    report = json.loads(completed.stdout)
    candidate = report["candidates"]["mock_s2s"]
    (group,) = candidate["conditions"]
    assert group["condition"] is None
    assert group["missing_case_ids"] == []
    assert group["latency"]["status"] == "VALID"
    assert group["latency"]["valid_measurements"] == 1
    assert group["latency"]["conversational_latency"] == 100
    assert candidate["overall_score"] is None
