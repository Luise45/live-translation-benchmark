"""Cascade candidate tests with fake providers; no external API calls."""

import wave
from io import BytesIO
from types import SimpleNamespace

import pytest

from app.candidates import c_deepgram_deepl_elevenlabs
from app.core.models import STTSegment


def make_wav(frames: int, rate: int = 24000) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"\x01\x00" * frames)
    return buffer.getvalue()


class FakeSTT:
    name = "fake-stt"
    init_kwargs = None

    def __init__(self, **kwargs):
        FakeSTT.init_kwargs = kwargs
        self.metadata = None

    def stream(
        self, audio_path, on_segment, *, started_at, source_language, cancel_event
    ):
        self.metadata = SimpleNamespace(
            audio_started_at_seconds=0.0,
            audio_finished_at_seconds=0.0,
            audio_duration_seconds=2.0,
            request_id="req-1",
        )
        on_segment(STTSegment(1, "Hal", False))
        on_segment(STTSegment(1, "Hallo", True))
        on_segment(STTSegment(2, "Welt", True))


class FakeTranslator:
    name = "fake-translation"
    calls = []
    warm_ups = 0

    def translate(self, text, *, source_language, target_language):
        FakeTranslator.calls.append((source_language, target_language))
        return {"Hallo": "Hello", "Welt": "World"}[text]

    def warm_up(self):
        FakeTranslator.warm_ups += 1

    def close(self):
        pass


class FakeTTS:
    name = "fake-tts"
    audio_format = "wav"
    init_kwargs = None
    warm_ups = 0
    voice_id = "fake-voice"

    def __init__(self, **kwargs):
        FakeTTS.init_kwargs = kwargs

    def warm_up(self):
        FakeTTS.warm_ups += 1

    def synthesize(self, text):
        return make_wav(240)

    def synthesize_stream(self, text, *, on_chunk):
        on_chunk(b"\x01\x00" * 120)  # Silent lead-in: peak 1 is below SILENCE_PEAK.
        on_chunk(b"\xe8\x03" * 120)  # Audible: peak 1000.
        return make_wav(240)

    def close(self):
        pass


@pytest.fixture
def fake_providers(monkeypatch):
    FakeTranslator.calls = []
    FakeTranslator.warm_ups = 0
    FakeTTS.warm_ups = 0
    monkeypatch.setattr(c_deepgram_deepl_elevenlabs, "_load_env", lambda: None)
    monkeypatch.delenv("ELEVENLABS_SPEED", raising=False)
    monkeypatch.delenv("CASCADE_SEGMENT_PAUSE_MS", raising=False)
    monkeypatch.delenv("DEEPGRAM_ENDPOINTING_MS", raising=False)
    monkeypatch.setattr(c_deepgram_deepl_elevenlabs, "DeepgramSTTProvider", FakeSTT)
    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs, "DeepLTranslationProvider", FakeTranslator
    )
    monkeypatch.setattr(c_deepgram_deepl_elevenlabs, "ElevenLabsTTSProvider", FakeTTS)


def test_candidate_joins_segments_and_reports_chunk_based_ttfa(
    tmp_path, fake_providers
):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.architecture == "cascade"
    assert result.source_transcript == "Hallo Welt"
    assert result.translated_transcript == "Hello World"
    assert FakeTranslator.calls == [("DE", "EN-US"), ("DE", "EN-US")]
    assert FakeTTS.init_kwargs["target_language"] == "en"
    with wave.open(BytesIO(result.translated_audio), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (
            1,
            2,
            24000,
        )
        assert audio.getnframes() == 480
    assert result.output_audio_duration_s == pytest.approx(0.02)
    assert result.input_audio_duration_s == 2.0
    assert result.time_to_first_audio_ms is not None
    assert (
        result.metadata["ttfa_basis"]
        == "input_send_start_to_first_non_silent_tts_chunk"
    )
    assert result.metadata["time_to_first_chunk_ms"] <= result.time_to_first_audio_ms
    assert (
        result.metadata["time_to_first_complete_segment_ms"]
        >= result.time_to_first_audio_ms
    )
    assert (
        result.metadata["total_including_setup_ms"] >= result.total_processing_time_ms
    )
    assert result.metadata["synthesized_segments"] == 2
    assert [s["segment_id"] for s in result.metadata["segments"]] == [1, 2]
    assert {
        "received_at_ms",
        "queue_wait_ms",
        "translation_ms",
        "completed_at_ms",
    } <= set(result.metadata["segments"][0])
    assert [s["segment_id"] for s in result.metadata["audio_segments"]] == [1, 2]
    assert {"queue_wait_ms", "synthesis_ms", "completed_at_ms"} <= set(
        result.metadata["audio_segments"][0]
    )
    assert result.metadata["input_started_at_ms"] == 0.0
    last_segment_ms = max(
        s["completed_at_ms"] for s in result.metadata["audio_segments"]
    )
    assert result.metadata["completion_lag_ms"] == pytest.approx(last_segment_ms)


def test_completion_lag_is_none_without_input_end(
    tmp_path, fake_providers, monkeypatch
):
    class UnfinishedSTT(FakeSTT):
        def stream(self, *args, **kwargs):
            super().stream(*args, **kwargs)
            self.metadata.audio_finished_at_seconds = None

    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs, "DeepgramSTTProvider", UnfinishedSTT
    )
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.metadata["completion_lag_ms"] is None


def test_result_keeps_requested_target_language(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de-DE", "en-US"
        )
    )

    assert result.target_language == "en-US"
    assert result.metadata["service_target_language"] == "en-us"
    assert result.metadata["deepl_target_language"] == "EN-US"


def test_audibility_uses_openai_silence_threshold():
    from app.integrations.i_openai import SILENCE_PEAK

    assert not c_deepgram_deepl_elevenlabs.is_audible(b"")
    assert not c_deepgram_deepl_elevenlabs.is_audible(
        (SILENCE_PEAK - 1).to_bytes(2, "little", signed=True) * 4
    )
    assert c_deepgram_deepl_elevenlabs.is_audible(
        (-SILENCE_PEAK).to_bytes(2, "little", signed=True) * 4
    )


def test_join_inserts_silent_pause_between_segments():
    joined = c_deepgram_deepl_elevenlabs.join_wav_segments(
        [make_wav(10), make_wav(10)], pause_ms=1
    )
    with wave.open(BytesIO(joined), "rb") as audio:
        assert audio.getnframes() == 10 + 24 + 10
        frames = audio.readframes(audio.getnframes())
    assert frames[20:68] == b"\x00" * 48


def test_speed_and_pause_come_from_env_and_reach_provider(
    tmp_path, fake_providers, monkeypatch
):
    monkeypatch.setenv("ELEVENLABS_SPEED", "0.9")
    monkeypatch.setenv("CASCADE_SEGMENT_PAUSE_MS", "300")
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))
    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )
    assert FakeTTS.init_kwargs["speed"] == 0.9
    assert result.metadata["tts_speed"] == 0.9
    assert result.metadata["segment_pause_ms"] == 300
    with wave.open(BytesIO(result.translated_audio), "rb") as audio:
        assert audio.getnframes() == 480 + 7200


@pytest.mark.parametrize(
    "name", ["ELEVENLABS_SPEED", "CASCADE_SEGMENT_PAUSE_MS", "DEEPGRAM_ENDPOINTING_MS"]
)
def test_invalid_env_number_names_the_variable(fake_providers, monkeypatch, name):
    monkeypatch.setenv(name, "fast")
    with pytest.raises(ValueError, match=name):
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate()


@pytest.mark.parametrize("speed", [0.5, 1.5])
def test_invalid_speed_is_rejected(fake_providers, speed):
    with pytest.raises(ValueError, match="speed"):
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate(
            tts_speed=speed
        )


def test_join_rejects_segments_with_other_sample_rate():
    with pytest.raises(ValueError):
        c_deepgram_deepl_elevenlabs.join_wav_segments(
            [make_wav(10), make_wav(10, rate=16000)]
        )


def test_missing_input_file_fails_before_providers(tmp_path, fake_providers):
    with pytest.raises(FileNotFoundError):
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            tmp_path / "missing.wav", "de", "en"
        )


def test_candidate_loads_env_without_overriding_shell(tmp_path, monkeypatch):
    import os

    (tmp_path / ".env").write_text(
        "DEEPL_API_KEY=from-file\nELEVEN_API_KEY=from-file\n"
    )
    module_dir = tmp_path / "backend" / "app" / "candidates"
    module_dir.mkdir(parents=True)
    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs,
        "__file__",
        str(module_dir / "c_deepgram_deepl_elevenlabs.py"),
    )
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    monkeypatch.setenv("ELEVEN_API_KEY", "from-shell")

    c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate()

    assert os.environ["DEEPL_API_KEY"] == "from-file"
    assert os.environ["ELEVEN_API_KEY"] == "from-shell"


def test_cascade_is_registered_without_importing_provider(monkeypatch):
    from app.benchmark import runner

    calls = []
    candidate = object()

    def load(name):
        calls.append(name)
        return SimpleNamespace(
            DeepgramDeepLElevenLabsCascadeCandidate=lambda: candidate
        )

    monkeypatch.setattr(runner.importlib, "import_module", load)
    assert "cascade_deepgram_deepl_elevenlabs" in runner.available_candidates()
    assert runner.load_candidate("cascade_deepgram_deepl_elevenlabs") is candidate
    assert calls == ["app.candidates.c_deepgram_deepl_elevenlabs"]


def test_usage_and_costs_are_recorded_per_stage(tmp_path, fake_providers, monkeypatch):
    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs,
        "load_price_config",
        lambda name: {
            "retrieved": "2026-12-09",
            "stages": {
                "stt": {
                    "billing": "audio_minutes",
                    "unit_price": 0.006,
                    "currency": "USD",
                },
                "mt": {
                    "billing": "characters_per_million",
                    "unit_price": 20.0,
                    "currency": "USD",
                },
                "tts": {
                    "billing": "characters_per_thousand",
                    "unit_price": 0.04,
                    "currency": "USD",
                },
            },
        },
    )
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    usage = result.metadata["usage"]
    assert usage["stt"] == {"audio_seconds": 2.0}
    assert usage["mt"] == {"characters": len("Hallo") + len("Welt")}
    assert usage["tts"]["characters"] == len("Hello") + len("World")
    assert usage["tts"]["audio_seconds"] == pytest.approx(0.02)
    stages = result.metadata["costs"]["stages"]
    assert stages["stt"]["cost"] == pytest.approx(2.0 / 60 * 0.006)
    assert stages["mt"]["cost"] == pytest.approx(9 / 1_000_000 * 20.0)
    assert stages["tts"]["cost"] == pytest.approx(10 / 1_000 * 0.04)
    assert result.cost_usd == pytest.approx(
        sum(stage["cost"] for stage in stages.values())
    )


def test_cost_is_unknown_without_price_config(tmp_path, fake_providers, monkeypatch):
    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs, "load_price_config", lambda name: None
    )
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.cost_usd is None
    assert result.metadata["costs"] is None
    assert result.metadata["usage"]["mt"]["characters"] == 9


def test_warm_up_is_on_by_default_and_opens_translation_and_tts(
    tmp_path, fake_providers
):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.metadata["warm_up_enabled"] is True
    assert (FakeTranslator.warm_ups, FakeTTS.warm_ups) == (1, 1)


def test_warm_up_can_be_turned_off(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate(
        warm_up=False
    ).translate(audio_path, "de", "en")

    assert result.metadata["warm_up_enabled"] is False
    assert (FakeTranslator.warm_ups, FakeTTS.warm_ups) == (0, 0)


def test_endpointing_defaults_to_300_ms(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert FakeSTT.init_kwargs["endpointing_ms"] == 300
    assert result.metadata["endpointing_ms"] == 300


def test_endpointing_comes_from_env_and_reaches_provider(
    tmp_path, fake_providers, monkeypatch
):
    monkeypatch.setenv("DEEPGRAM_ENDPOINTING_MS", "500")
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert FakeSTT.init_kwargs["endpointing_ms"] == 500
    assert result.metadata["endpointing_ms"] == 500


@pytest.mark.parametrize("value", ["0", "-300", "300.5"])
def test_invalid_endpointing_is_rejected(fake_providers, monkeypatch, value):
    monkeypatch.setenv("DEEPGRAM_ENDPOINTING_MS", value)
    with pytest.raises(ValueError, match="Endpointing"):
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate()


def test_result_has_timeline_since_input_start(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.source_start == 0.0
    assert result.source_end == 0.0
    assert result.first_target_audio == pytest.approx(
        result.time_to_first_audio_ms / 1000
    )
    # Two segments, each with one audible chunk: the last one ends the output.
    assert result.target_end >= result.first_target_audio
    assert result.target_end * 1000 <= result.total_processing_time_ms


def test_timeline_has_no_target_values_without_audible_output(
    tmp_path, fake_providers, monkeypatch
):
    class SilentTTS(FakeTTS):
        def synthesize_stream(self, text, *, on_chunk):
            on_chunk(b"\x01\x00" * 120)
            return make_wav(240)

    monkeypatch.setattr(c_deepgram_deepl_elevenlabs, "ElevenLabsTTSProvider", SilentTTS)
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.source_start == 0.0
    assert result.first_target_audio is None
    assert result.target_end is None


def test_tts_voice_is_recorded(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.metadata["tts_voice"] == "fake-voice"


def test_turn_gap_and_tail_latency_are_recorded(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    # Input start and end are both 0 in FakeSTT, so the turn gap equals the TTFA.
    assert result.metadata["turn_gap_ms"] == pytest.approx(
        result.time_to_first_audio_ms
    )
    # Two segments of 10 ms each are played one after the other.
    assert result.metadata["tail_latency_ms"] >= 20
    assert result.metadata["tail_latency_ms"] >= result.metadata["completion_lag_ms"]


def test_tail_latency_includes_segment_pause(tmp_path, fake_providers, monkeypatch):
    monkeypatch.setenv("CASCADE_SEGMENT_PAUSE_MS", "300")
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.metadata["tail_latency_ms"] >= 20 + 300


def test_turn_gap_and_tail_latency_are_none_without_input_end(
    tmp_path, fake_providers, monkeypatch
):
    class UnfinishedSTT(FakeSTT):
        def stream(self, *args, **kwargs):
            super().stream(*args, **kwargs)
            self.metadata.audio_finished_at_seconds = None

    monkeypatch.setattr(
        c_deepgram_deepl_elevenlabs, "DeepgramSTTProvider", UnfinishedSTT
    )
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = (
        c_deepgram_deepl_elevenlabs.DeepgramDeepLElevenLabsCascadeCandidate().translate(
            audio_path, "de", "en"
        )
    )

    assert result.metadata["turn_gap_ms"] is None
    assert result.metadata["tail_latency_ms"] is None
