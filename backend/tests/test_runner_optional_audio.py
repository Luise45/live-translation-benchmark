"""Shared runner storage for audio and text-only candidates, without APIs."""

import json
from dataclasses import replace

import pytest

from app.benchmark.runner import _run_one, _append_record
from app.core.models import BenchmarkCase, CandidateResult


@pytest.mark.parametrize("audio", [None, b"test-audio-bytes"])
def test_optional_audio_and_unknown_cost_are_persisted(tmp_path, audio):
    result = CandidateResult(
        provider="test", architecture="cascade", source_language="de", target_language="en",
        source_transcript="Hallo", translated_transcript="Hello", translated_audio=audio,
        time_to_first_audio_ms=None, total_processing_time_ms=12,
        candidate="text_or_audio", model="test", input_audio_duration_s=1,
        output_audio_duration_s=None if audio is None else 1,
        output_sample_rate=None if audio is None else 24000,
        cost_usd=None, metadata={},
    )

    class Candidate:
        name = "text_or_audio"

        def translate(self, *args):
            return replace(result)

    (tmp_path / "audio").mkdir()
    record = _run_one(Candidate(), BenchmarkCase("test", tmp_path / "input.wav", "de", "en"), 1, tmp_path)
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
