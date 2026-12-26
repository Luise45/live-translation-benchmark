import json

import pytest

from app.benchmark.performance_checks.evaluate_run import load_results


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
