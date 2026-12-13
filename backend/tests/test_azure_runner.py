"""Azure Live Interpreter candidate in the central runner; fake Speech SDK, no API calls."""

import json
import os
import wave
from types import SimpleNamespace

import pytest

from app.benchmark.runner import run_benchmark
from app.benchmark.summarize_run import summarize
from app.candidates import c_azure_live_interpreter
from app.core.models import BenchmarkCase, BenchmarkConfig
from app.integrations import i_azure_live_interpreter as azure
from tests.fake_azure_sdk import fake_sdk, recognized, synthesized, wav_chunk


def translating(recognizer):
    recognizer.recognized.emit(recognized("Hello.", "Hallo."))
    recognizer.synthesizing.emit(synthesized(wav_chunk(b"\xe8\x03" * 1600, 24000)))
    recognizer.synthesizing.emit(synthesized(b""))
    recognizer.session_stopped.emit(None)


@pytest.fixture
def azure_with_fake_sdk(monkeypatch):
    monkeypatch.setattr(c_azure_live_interpreter, "_load_env", lambda: None)
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-key")
    monkeypatch.setenv("AZURE_SPEECH_ENDPOINT", "wss://example")
    for name in [n for n in os.environ if n.startswith("AZURE_SPEECH_VOICE")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("AZURE_SPEECH_VOICE", "en-US-JennyNeural")

    def use(scenario):
        monkeypatch.setattr(azure, "_sdk", lambda: fake_sdk(scenario))

    use(translating)
    return use


def test_runner_executes_azure_in_both_directions_with_repetitions_and_errors(
    tmp_path, azure_with_fake_sdk
):
    client = tmp_path / "client.wav"
    agent = tmp_path / "agent.wav"
    # 0.2 s of audio keeps the real-time pacing short.
    client.write_bytes(wav_chunk(b"\x00\x00" * 3200))
    agent.write_bytes(wav_chunk(b"\x00\x00" * 3200))
    cases = [
        BenchmarkCase("d1_t01", client, "en", "de", tags={"speaker": "client"}),
        BenchmarkCase("d1_t02", agent, "de", "en", tags={"speaker": "agent"}),
        BenchmarkCase(
            "d1_t03", tmp_path / "missing.wav", "en", "de", tags={"speaker": "client"}
        ),
    ]

    records = run_benchmark(
        BenchmarkConfig(
            candidates=["azure_live_interpreter"],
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
    assert first["architecture"] == "s2s"
    assert first["translated_transcript"] == "Hallo."
    assert first["time_to_first_audio_ms"] is not None
    assert first["metadata"]["usage"]["input_audio"]["audio_seconds"] == pytest.approx(
        0.2
    )
    assert first["metadata"]["usage"]["output_audio"]["audio_seconds"] == pytest.approx(
        1600 / 24000
    )
    assert first["cost_usd"] > 0

    for record in records[:4]:
        with wave.open(str(run_dir / record.audio_file), "rb") as audio:
            assert audio.getframerate() == 24000

    summary = {row["direction"]: row for row in summarize(run_dir)}
    assert summary["en->de"]["runs"] == 4 and summary["en->de"]["failed"] == 2
    assert summary["de->en"]["runs"] == 2 and summary["de->en"]["failed"] == 0
    assert summary["de->en"]["speakers"] == ["agent"]


def test_service_error_reaches_runner_without_details(tmp_path, azure_with_fake_sdk):
    def failing(recognizer):
        recognizer.canceled.emit(
            SimpleNamespace(
                reason="error",
                error_code="AuthenticationFailure",
                error_details="private detail",
            )
        )

    azure_with_fake_sdk(failing)
    audio = tmp_path / "input.wav"
    audio.write_bytes(wav_chunk(b"\x00\x00" * 1600))

    (record,) = run_benchmark(
        BenchmarkConfig(
            candidates=["azure_live_interpreter"],
            cases=[BenchmarkCase("case", audio, "de", "en")],
            output_dir=tmp_path,
        )
    )

    assert record.result is None
    assert "AuthenticationFailure" in record.error
    assert "private" not in record.error
