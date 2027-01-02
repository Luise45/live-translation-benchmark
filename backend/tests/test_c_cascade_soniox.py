"""Soniox cascade candidate tests with fake providers; no external API calls."""

import wave
from io import BytesIO
from types import SimpleNamespace

import pytest

from app.candidates import c_cascade_soniox
from app.core.models import STTSegment
from tests.test_c_deepgram_deepl_elevenlabs import FakeTTS, make_wav


class FakeSonioxTTS(FakeTTS):
    voice = "test-voice"
    warm_ups = 0

    def warm_up(self):
        FakeSonioxTTS.warm_ups += 1


class FakeSonioxSTT:
    name = "fake-soniox"
    init_kwargs = None

    def __init__(self, **kwargs):
        FakeSonioxSTT.init_kwargs = kwargs
        self.metadata = None

    def stream(
        self, audio_path, on_segment, *, started_at, source_language, cancel_event
    ):
        self.metadata = SimpleNamespace(
            audio_started_at_seconds=0.0,
            audio_finished_at_seconds=0.0,
            audio_duration_seconds=2.0,
            original_texts={1: "Hallo", 2: "Welt"},
        )
        on_segment(STTSegment(1, "Hello", True, 0.0, 0.5))
        on_segment(STTSegment(2, "World", True, 0.5, 0.5))


@pytest.fixture
def fake_providers(monkeypatch):
    monkeypatch.setattr(c_cascade_soniox, "_load_env", lambda: None)
    monkeypatch.delenv("SONIOX_TTS_SPEED", raising=False)
    monkeypatch.delenv("CASCADE_SEGMENT_PAUSE_MS", raising=False)
    monkeypatch.delenv("SONIOX_MAX_ENDPOINT_DELAY_MS", raising=False)
    monkeypatch.setattr(c_cascade_soniox, "SonioxTranslatingSTTProvider", FakeSonioxSTT)
    monkeypatch.setattr(c_cascade_soniox, "SonioxTTSProvider", FakeSonioxTTS)


def test_candidate_speaks_soniox_translations(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = c_cascade_soniox.SonioxCascadeCandidate().translate(audio_path, "de", "en")

    assert result.architecture == "cascade"
    assert result.source_transcript == "Hallo Welt"
    assert result.translated_transcript == "Hello World"
    assert FakeSonioxSTT.init_kwargs["target_language"] == "en"
    assert FakeSonioxTTS.init_kwargs["target_language"] == "en"
    assert result.metadata["tts_voice"] == "test-voice"
    with wave.open(BytesIO(result.translated_audio), "rb") as audio:
        assert audio.getframerate() == 24000
        assert audio.getnframes() == 480
    assert result.time_to_first_audio_ms is not None
    assert [s["segment_id"] for s in result.metadata["segments"]] == [1, 2]
    assert [s["segment_id"] for s in result.metadata["audio_segments"]] == [1, 2]
    last_segment_ms = max(
        s["completed_at_ms"] for s in result.metadata["audio_segments"]
    )
    assert result.metadata["completion_lag_ms"] == pytest.approx(last_segment_ms)


def test_timeline_fields_use_the_input_start_as_zero(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = c_cascade_soniox.SonioxCascadeCandidate().translate(audio_path, "de", "en")

    assert result.source_start == 0.0
    assert result.source_end == 0.0
    assert result.first_target_audio == pytest.approx(
        result.time_to_first_audio_ms / 1000
    )
    assert result.target_end >= result.first_target_audio


def test_completion_lag_is_none_without_input_end(
    tmp_path, fake_providers, monkeypatch
):
    class UnfinishedSTT(FakeSonioxSTT):
        def stream(self, *args, **kwargs):
            super().stream(*args, **kwargs)
            self.metadata.audio_finished_at_seconds = None

    monkeypatch.setattr(c_cascade_soniox, "SonioxTranslatingSTTProvider", UnfinishedSTT)
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = c_cascade_soniox.SonioxCascadeCandidate().translate(audio_path, "de", "en")

    assert result.metadata["completion_lag_ms"] is None


def test_result_keeps_requested_target_language(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = c_cascade_soniox.SonioxCascadeCandidate().translate(
        audio_path, "de-DE", "en-US"
    )

    assert result.target_language == "en-US"
    assert result.metadata["service_target_language"] == "en-us"


def test_usage_and_costs_are_recorded_per_stage(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = c_cascade_soniox.SonioxCascadeCandidate().translate(audio_path, "de", "en")

    usage = result.metadata["usage"]
    assert usage["stt_mt"] == {"audio_seconds": 2.0}
    assert usage["tts"]["characters"] == len("Hello") + len("World")
    assert usage["tts"]["audio_seconds"] == pytest.approx(0.02)
    stages = result.metadata["costs"]["stages"]
    assert stages["stt_mt"]["cost"] == pytest.approx(2.0 / 3600 * 0.18)
    assert stages["tts"]["cost"] == pytest.approx(0.02 / 3600 * 0.70)
    assert result.cost_usd == pytest.approx(
        stages["stt_mt"]["cost"] + stages["tts"]["cost"]
    )


def test_pass_through_translation_returns_text_unchanged():
    translator = c_cascade_soniox.PassThroughTranslation()
    assert (
        translator.translate(" Hello ", source_language="de", target_language="en")
        == " Hello "
    )


@pytest.mark.parametrize(
    "name",
    ["SONIOX_TTS_SPEED", "CASCADE_SEGMENT_PAUSE_MS", "SONIOX_MAX_ENDPOINT_DELAY_MS"],
)
def test_invalid_env_number_names_the_variable(fake_providers, monkeypatch, name):
    monkeypatch.setenv(name, "fast")
    with pytest.raises(ValueError, match=name):
        c_cascade_soniox.SonioxCascadeCandidate()


@pytest.mark.parametrize("speed", [0.5, 1.5])
def test_invalid_speed_is_rejected(fake_providers, speed):
    with pytest.raises(ValueError, match="speed"):
        c_cascade_soniox.SonioxCascadeCandidate(tts_speed=speed)


def test_max_endpoint_delay_defaults_to_1500_ms(fake_providers):
    assert c_cascade_soniox.SonioxCascadeCandidate().max_endpoint_delay_ms == 1500


def test_max_endpoint_delay_comes_from_env(tmp_path, fake_providers, monkeypatch):
    monkeypatch.setenv("SONIOX_MAX_ENDPOINT_DELAY_MS", "2000")
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))
    result = c_cascade_soniox.SonioxCascadeCandidate().translate(audio_path, "de", "en")
    assert FakeSonioxSTT.init_kwargs["max_endpoint_delay_ms"] == 2000
    assert result.metadata["max_endpoint_delay_ms"] == 2000


@pytest.mark.parametrize("delay", [499, 3001, 1500.5, float("nan")])
def test_invalid_max_endpoint_delay_is_rejected(fake_providers, delay):
    with pytest.raises(ValueError, match="Max endpoint delay"):
        c_cascade_soniox.SonioxCascadeCandidate(max_endpoint_delay_ms=delay)


@pytest.mark.parametrize("enabled", [True, False])
def test_warm_up_opens_tts_connection_only_when_enabled(
    tmp_path, fake_providers, enabled
):
    FakeSonioxTTS.warm_ups = 0
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))
    result = c_cascade_soniox.SonioxCascadeCandidate(warm_up=enabled).translate(
        audio_path, "de", "en"
    )
    assert FakeSonioxTTS.warm_ups == (1 if enabled else 0)
    assert result.metadata["warm_up_enabled"] is enabled


def test_soniox_cascade_is_registered_in_runner():
    from app.benchmark import runner

    assert runner.CANDIDATES["cascade_soniox"] == (
        "app.candidates.c_cascade_soniox",
        "SonioxCascadeCandidate",
    )


def _glossary(tmp_path):
    from app.benchmark.glossary import load_glossary

    path = tmp_path / "glossary.json"
    path.write_text(
        '{"terms": [{"de": "Abschlagszahlung", "en": "installment payment"},'
        ' {"de": "Zählerstand"}]}',
        encoding="utf-8",
    )
    return load_glossary(path)


def test_glossary_terms_go_to_soniox_context(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))
    candidate = c_cascade_soniox.SonioxCascadeCandidate()
    candidate.set_glossary(_glossary(tmp_path))

    result = candidate.translate(audio_path, "de", "en")

    assert FakeSonioxSTT.init_kwargs["terms"] == ["Abschlagszahlung", "Zählerstand"]
    assert FakeSonioxSTT.init_kwargs["translation_terms"] == [
        ("Abschlagszahlung", "installment payment")
    ]
    assert result.metadata["glossary_stt_terms"] == 2
    assert result.metadata["glossary_translation_terms"] == 1


def test_without_glossary_no_terms_are_sent(tmp_path, fake_providers):
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(make_wav(10, rate=16000))

    result = c_cascade_soniox.SonioxCascadeCandidate().translate(audio_path, "de", "en")

    assert FakeSonioxSTT.init_kwargs["terms"] == []
    assert FakeSonioxSTT.init_kwargs["translation_terms"] == []
    assert result.metadata["glossary_stt_terms"] == 0


def test_soniox_declares_glossary_support():
    support = c_cascade_soniox.SonioxCascadeCandidate.glossary_support
    assert support.stt and support.translation
