"""Integration of the cascade candidate with the central runner; fake providers, no API calls."""

import json
import wave

import pytest

from app.benchmark.runner import run_benchmark
from app.benchmark.summarize_run import summarize
from app.candidates import c_deepgram_deepl_elevenlabs
from app.core.models import BenchmarkCase, BenchmarkConfig
from tests.test_c_deepgram_deepl_elevenlabs import FakeSTT, FakeTTS, make_wav


class Translator:
    name = "fake-translation"

    def translate(self, text, *, source_language, target_language):
        return f"{target_language}: {text}"

    def warm_up(self):
        pass

    def close(self):
        pass


@pytest.fixture
def cascade_with_fakes(monkeypatch):
    monkeypatch.setattr(c_deepgram_deepl_elevenlabs, "_load_env", lambda: None)
    monkeypatch.delenv("ELEVENLABS_SPEED", raising=False)
    monkeypatch.delenv("CASCADE_SEGMENT_PAUSE_MS", raising=False)
    monkeypatch.setattr(c_deepgram_deepl_elevenlabs, "DeepgramSTTProvider", FakeSTT)
    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs, "DeepLTranslationProvider", Translator
    )
    monkeypatch.setattr(c_deepgram_deepl_elevenlabs, "ElevenLabsTTSProvider", FakeTTS)


def test_runner_executes_cascade_in_both_directions_with_repetitions_and_errors(
    tmp_path, cascade_with_fakes
):
    client = tmp_path / "client.wav"
    agent = tmp_path / "agent.wav"
    client.write_bytes(make_wav(10, rate=16000))
    agent.write_bytes(make_wav(10, rate=16000))
    cases = [
        BenchmarkCase("d1_t01", client, "en", "de", tags={"speaker": "client"}),
        BenchmarkCase("d1_t02", agent, "de", "en", tags={"speaker": "agent"}),
        BenchmarkCase(
            "d1_t03", tmp_path / "missing.wav", "en", "de", tags={"speaker": "client"}
        ),
    ]

    records = run_benchmark(
        BenchmarkConfig(
            candidates=["cascade_deepgram_deepl_elevenlabs"],
            cases=cases,
            repetitions=2,
            output_dir=tmp_path / "results",
        )
    )

    assert len(records) == 6
    assert [r.error is None for r in records] == [True, True, True, True, False, False]
    assert all("FileNotFoundError" in r.error for r in records if r.error)

    (run_dir,) = (tmp_path / "results").iterdir()
    saved = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text().splitlines()
    ]
    assert len(saved) == 6
    assert all("translated_audio" not in (row["result"] or {}) for row in saved)
    first = saved[0]["result"]
    assert first["architecture"] == "cascade"
    assert first["target_language"] == "de"
    assert first["metadata"]["segments"] and first["metadata"]["audio_segments"]

    for record in records[:4]:
        with wave.open(str(run_dir / record.audio_file), "rb") as audio:
            assert audio.getframerate() == 24000

    summary = {row["direction"]: row for row in summarize(run_dir)}
    assert summary["en->de"]["runs"] == 4 and summary["en->de"]["failed"] == 2
    assert summary["de->en"]["runs"] == 2 and summary["de->en"]["failed"] == 0
    assert summary["de->en"]["speakers"] == ["agent"]


def test_processing_failure_names_stage_in_runner_error(
    tmp_path, cascade_with_fakes, monkeypatch
):
    class FailingTranslator(Translator):
        def translate(self, text, *, source_language, target_language):
            raise ValueError("provider detail")

    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs, "DeepLTranslationProvider", FailingTranslator
    )
    audio = tmp_path / "input.wav"
    audio.write_bytes(make_wav(10, rate=16000))

    (record,) = run_benchmark(
        BenchmarkConfig(
            candidates=["cascade_deepgram_deepl_elevenlabs"],
            cases=[BenchmarkCase("case", audio, "de", "en")],
            output_dir=tmp_path,
        )
    )

    assert "stage=translation" in record.error
    assert "segment_id=1" in record.error
    assert "provider detail" not in record.error
