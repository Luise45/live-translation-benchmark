"""Integration tests: error handling and retries in the runner, without APIs."""

import json
from dataclasses import replace

import pytest

from app.benchmark import runner
from app.core.errors import BENCHMARK_ERROR, FAILED, SUCCESS, UNSUPPORTED
from app.core.models import BenchmarkCase, BenchmarkConfig, CandidateResult

RESULT = CandidateResult(
    provider="test",
    architecture="s2s",
    source_language="de",
    target_language="en",
    source_transcript="Hallo",
    translated_transcript="Hello",
    translated_audio=b"audio",
    time_to_first_audio_ms=100.0,
    total_processing_time_ms=200.0,
    candidate="fake",
    model="test",
    input_audio_duration_s=1.0,
    output_audio_duration_s=1.0,
    output_sample_rate=24000,
    cost_usd=None,
    metadata={},
)


class FakeCandidate:
    """Raises the given errors in order, then returns a result."""

    name = "fake"

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def translate(self, *args):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return replace(RESULT)


@pytest.fixture
def sleeps(monkeypatch):
    calls = []
    monkeypatch.setattr(runner.time, "sleep", calls.append)
    return calls


def run(tmp_path, candidate, max_attempts=1):
    (tmp_path / "audio").mkdir(exist_ok=True)
    case = BenchmarkCase("d1_t01", tmp_path / "in.wav", "de", "en")
    return runner._run_one(candidate, case, 1, tmp_path, max_attempts=max_attempts)


def test_success_has_status_success(tmp_path, sleeps):
    record = run(tmp_path, FakeCandidate())
    assert record.status == SUCCESS
    assert record.error is None
    assert record.error_category is None
    assert record.attempts == 1
    assert record.retry_errors == []


@pytest.mark.parametrize(
    ("exc", "status", "category", "failure"),
    [
        (
            RuntimeError("Gemini returned only silence (no translated speech)"),
            FAILED,
            "InvalidProviderOutputError",
            "INVALID_OUTPUT",
        ),
        (
            TimeoutError("Live Interpreter did not finish within the timeout."),
            FAILED,
            "ProviderTimeoutError",
            "TIMEOUT",
        ),
        (
            ValueError("Unknown language code: 'xyz'"),
            UNSUPPORTED,
            "UnsupportedCapabilityError",
            "UNSUPPORTED",
        ),
        (
            ValueError("Set GEMINI_API_KEY in .env"),
            BENCHMARK_ERROR,
            "BenchmarkInfrastructureError",
            "BENCHMARK_ERROR",
        ),
        (
            KeyError("internal bug"),
            BENCHMARK_ERROR,
            "UnclassifiedError",
            "UNCLASSIFIED",
        ),
    ],
)
def test_errors_get_status_and_category(
    tmp_path, sleeps, exc, status, category, failure
):
    record = run(tmp_path, FakeCandidate(exc))
    assert record.result is None
    assert record.status == status
    assert record.error_category == category
    assert record.failure_category == failure
    assert record.error  # cause is kept for debugging


def test_default_is_no_retry(tmp_path, sleeps):
    candidate = FakeCandidate(TimeoutError("No setupComplete from Gemini within 15 s"))
    record = run(tmp_path, candidate)
    assert candidate.calls == 1
    assert record.status == FAILED
    assert record.attempts == 1
    assert sleeps == []


def test_retry_before_processing_started(tmp_path, sleeps):
    candidate = FakeCandidate(TimeoutError("No setupComplete from Gemini within 15 s"))
    record = run(tmp_path, candidate, max_attempts=2)
    assert candidate.calls == 2
    assert record.status == SUCCESS
    assert record.attempts == 2
    assert record.retry_errors == ["ProviderTimeoutError"]
    assert len(sleeps) == 1


def test_no_retry_when_audio_may_be_processed(tmp_path, sleeps):
    # timeout while streaming: a retry could process and bill the audio twice
    candidate = FakeCandidate(
        TimeoutError("Live Interpreter did not finish within the timeout.")
    )
    record = run(tmp_path, candidate, max_attempts=3)
    assert candidate.calls == 1
    assert record.status == FAILED
    assert sleeps == []


def test_retries_stop_at_max_attempts(tmp_path, sleeps):
    errors = [RuntimeError("ElevenLabs HTTP 429 (too_many_requests)")] * 5
    candidate = FakeCandidate(*errors)
    record = run(tmp_path, candidate, max_attempts=3)
    assert candidate.calls == 3
    assert record.status == FAILED
    assert record.error_category == "RateLimitError"
    assert record.attempts == 3
    assert record.retry_errors == ["RateLimitError", "RateLimitError"]


def test_results_jsonl_has_new_fields_and_no_secret(tmp_path, sleeps, monkeypatch):
    monkeypatch.setenv("DEEPL_VOICE_API_KEY", "secret-key-123456")
    exc = RuntimeError(
        "DeepL session request failed: HTTP 403: key secret-key-123456 token=abc123456789"
    )
    record = run(tmp_path, FakeCandidate(exc))
    runner._append_record(record, tmp_path)
    text = (tmp_path / "results.jsonl").read_text(encoding="utf-8")
    assert "secret-key-123456" not in text
    assert "abc123456789" not in text
    saved = json.loads(text)
    assert saved["status"] == BENCHMARK_ERROR
    assert saved["error_category"] == "ProviderAccessError"
    assert saved["failure_category"] == "ACCESS_DENIED"
    assert saved["attempts"] == 1


def test_run_benchmark_uses_max_attempts(tmp_path, sleeps, monkeypatch):
    candidate = FakeCandidate(TimeoutError("No setupComplete from Gemini within 15 s"))
    monkeypatch.setattr(runner, "load_candidate", lambda name: candidate)
    case = BenchmarkCase("d1_t01", tmp_path / "in.wav", "de", "en")
    records = runner.run_benchmark(
        BenchmarkConfig(
            candidates=["fake"], cases=[case], output_dir=tmp_path, max_attempts=2
        )
    )
    assert records[0].status == SUCCESS
    assert records[0].attempts == 2


def test_cli_rejects_max_attempts_below_one(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--candidates", "mock_s2s", "--max-attempts", "0", "--level", "x"],
    )
    with pytest.raises(SystemExit):
        runner.main()
    assert "--max-attempts must be at least 1" in capsys.readouterr().err
