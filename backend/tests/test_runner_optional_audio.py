"""Shared runner storage for audio and text-only candidates, without APIs."""

import json
from dataclasses import replace

import pytest

from app.benchmark.runner import _append_record, _run_one
from app.core.models import BenchmarkCase, CandidateResult


@pytest.mark.parametrize("audio", [None, b"test-audio-bytes"])
def test_optional_audio_and_unknown_cost_are_persisted(tmp_path, audio):
    result = CandidateResult(
        provider="test",
        architecture="cascade",
        source_language="de",
        target_language="en",
        source_transcript="Hallo",
        translated_transcript="Hello",
        translated_audio=audio,
        time_to_first_audio_ms=None,
        total_processing_time_ms=12,
        candidate="text_or_audio",
        model="test",
        input_audio_duration_s=1,
        output_audio_duration_s=None if audio is None else 1,
        output_sample_rate=None if audio is None else 24000,
        cost_usd=None,
        metadata={},
    )

    class Candidate:
        name = "text_or_audio"

        def translate(self, *args):
            return replace(result)

    (tmp_path / "audio").mkdir()
    record = _run_one(
        Candidate(),
        BenchmarkCase("test", tmp_path / "input.wav", "de", "en"),
        1,
        tmp_path,
    )
    assert record.error is None
    if audio is None:
        assert record.audio_file is None
        assert list((tmp_path / "audio").iterdir()) == []
    else:
        assert (tmp_path / record.audio_file).read_bytes() == audio
    _append_record(record, tmp_path)
    saved = json.loads((tmp_path / "results.jsonl").read_text())
    assert saved["result"]["cost_usd"] is None
    assert "translated_audio" not in saved["result"]
    assert saved["result"]["translated_transcript"] == "Hello"


def test_same_timestamp_runs_have_separate_directories(tmp_path, monkeypatch):
    from datetime import datetime

    from app.benchmark import runner
    from app.core.models import BenchmarkConfig

    class Clock:
        @staticmethod
        def now(*args):
            return datetime(2026, 1, 1)

    monkeypatch.setattr(runner, "datetime", Clock)
    config = BenchmarkConfig(candidates=[], cases=[], output_dir=tmp_path)
    runner.run_benchmark(config)
    runner.run_benchmark(config)
    assert len(list(tmp_path.iterdir())) == 2


def test_runner_time_excludes_audio_file_write(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from app.benchmark import runner

    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(ticks))

    class Candidate:
        name = "fake"

        def translate(self, *args):
            return SimpleNamespace(translated_audio=b"audio")

    (tmp_path / "audio").mkdir()
    record = runner._run_one(
        Candidate(), BenchmarkCase("case", Path("unused"), "de", "en"), 1, tmp_path
    )
    assert record.error is None
    assert record.runner_wall_time_ms == 250


def test_openai_is_registered_without_importing_or_calling_provider(monkeypatch):
    from types import SimpleNamespace

    from app.benchmark import runner

    calls = []
    candidate = object()

    def load(name):
        calls.append(name)
        return SimpleNamespace(OpenAICandidate=lambda: candidate)

    monkeypatch.setattr(runner.importlib, "import_module", load)
    assert "openai_s2s" in runner.available_candidates()
    assert runner.load_candidate("openai_s2s") is candidate
    assert calls == ["app.candidates.c_openai"]
