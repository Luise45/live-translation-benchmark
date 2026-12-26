# Unit tests for the Google cascade candidate (no API calls).
# python3.14 -m pytest -v .\test_google_cascade_unit.py
import importlib
import math
import time
import wave
from io import BytesIO
from types import SimpleNamespace

import pytest

MODULE = "app.candidates.c_cascade_google"
mod = importlib.import_module(MODULE)
RATE = 24000

# Setup for the cost tests. Information sourced from the costs yaml for Google.
PRICES = {
    "candidate": "cascade_google",
    "retrieved": "2026-12-15",
    "stages": {
        "stt": {"billing": "audio_minutes", "unit_price": 0.016, "currency": "USD"},
        "mt": {
            "billing": "characters_per_million",
            "unit_price": 20.0,
            "currency": "USD",
        },
        "tts": {
            "billing": "characters_per_million",
            "unit_price": 30.0,
            "currency": "USD",
        },
    },
}


def wav(ms: int, amplitude: int = 0) -> bytes:
    frames = RATE * ms // 1000
    pcm = (amplitude).to_bytes(2, "little", signed=True) * frames
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return buf.getvalue()


# Raw PCM16 chunk without WAV header, like the TTS streaming chunks.
def pcm(ms: int, amplitude: int = 0) -> bytes:
    return amplitude.to_bytes(2, "little", signed=True) * (RATE * ms // 1000)


def duration(data: bytes) -> float:
    with wave.open(BytesIO(data), "rb") as w:
        return w.getnframes() / w.getframerate()


def synthesized(text, audio):
    return SimpleNamespace(audio=audio, source=SimpleNamespace(text=text))


def stt_segment(
    segment_id=1,
    text="Hello world",
    final=True,
    start_seconds=0.0,
    duration_seconds=None,
    received_at_seconds=0.5,
):
    return SimpleNamespace(
        segment_id=segment_id,
        text=text,
        is_final=final,
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
        received_at_seconds=received_at_seconds,
    )


class FakeProvider:
    instances: list = []

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.closed = False
        self.warmed_up = 0
        type(self).instances.append(self)

    def close(self):
        self.closed = True


# does not have a set location yet. Needs an edit later.
class FakeTTS(FakeProvider):
    supports_streaming = True
    # change when other voice is used. Currenly always use Kore.
    voice = "de-DE-Chirp3-HD-Kore"


# translation is done with location eu currently.
class FakeTranslate(FakeProvider):
    location = "europe-west1"

    def warm_up(self):
        self.warmed_up += 1


# The provider needs to have the correct location and stt model
class FakeSTT(FakeProvider):
    model = "chirp_3"
    location = "eu"
    # pause rule settings the cascade writes into the metadata
    pause_ms = 300
    stable_ms = 300
    voice_rms = 300.0
    metadata = SimpleNamespace(
        audio_started_at_seconds=0.0,
        audio_finished_at_seconds=0.001,
        audio_duration_seconds=60.0,
        request_id="req-1",
        # segmentation info, same fields as GoogleStreamMetadata
        segmentation="pause_promotion",
        final_segments=1,
        promoted_segments=0,
        reconciliation_mismatches=0,
    )


# Segementation testing
def default_cascade(**kw):
    # Fake run_cascade: 2 STT segments, a silent + an audible chunk, 2 audio segments.
    kw["on_segment"](stt_segment(1, "Hel", final=False))
    kw["on_segment"](stt_segment(1, "Hello world"))
    translated = [SimpleNamespace(text="Hallo Welt"), SimpleNamespace(text="Tschüss")]
    kw["on_audio_chunk"](translated[0], pcm(20))  # silence
    time.sleep(0.02)
    kw["on_audio_chunk"](translated[0], pcm(20, amplitude=30000))
    kw["on_audio"](synthesized("Hallo Welt", wav(200, 1000)))
    kw["on_audio"](synthesized("Tschüss", wav(300, 1000)))
    return translated


@pytest.fixture
def setup(monkeypatch, tmp_path):
    FakeProvider.instances = []
    calls = {}
    behavior = {"cascade": default_cascade}

    def fake_run_cascade(audio_path, **kw):
        calls.update(kw, audio_path=audio_path)
        return behavior["cascade"](**kw)

    monkeypatch.delenv("CASCADE_SEGMENT_PAUSE_MS", raising=False)
    monkeypatch.setattr(mod, "_load_env", lambda: None)
    monkeypatch.setattr(mod, "load_price_config", lambda name: PRICES)
    monkeypatch.setattr(mod, "GoogleTTSProvider", FakeTTS)
    monkeypatch.setattr(mod, "GoogleStreamingSTTProvider", FakeSTT)
    monkeypatch.setattr(mod, "GoogleTranslationProvider", FakeTranslate)
    monkeypatch.setattr(mod, "run_cascade", fake_run_cascade)
    audio = tmp_path / "in.wav"
    audio.write_bytes(wav(100))
    return SimpleNamespace(audio=audio, calls=calls, behavior=behavior)


def run(setup, **init):
    return mod.CascadeCandidate(**init).translate(setup.audio, "en", "de")


# a missing audio file needs to be reported before any API calls.
def test_missing_audio_file_raises(setup, tmp_path):
    with pytest.raises(FileNotFoundError):
        mod.CascadeCandidate().translate(tmp_path / "nope.wav", "en", "de")


# The tests results should give out the needed information for evaluation.
def test_result_basics_and_transcripts(setup):
    result = run(setup)
    assert result.candidate == "cascade_google"
    assert result.provider == "google+google+google"
    assert result.architecture == "cascade"
    assert result.source_transcript == "Hello world"  # interim result is ignored
    assert result.translated_transcript == "Hallo Welt Tschüss"
    assert result.input_audio_duration_s == 60.0
    assert result.output_sample_rate == RATE
    assert result.metadata["tts_voice"] == "de-DE-Chirp3-HD-Kore"
    assert result.metadata["tts_streaming"] is True
    assert result.metadata["google_request_id"] == "req-1"
    assert result.metadata["synthesized_segments"] == 2
    assert result.metadata["translated_segments"] == 2


# the runner collects the language options form the metadata and they need to reach the provider.
def test_languages_and_tts_options_are_passed_on(setup):
    run(setup, tts_speed=0.9, tts_timeout_seconds=7.0)
    assert setup.calls["source_language"] == mod.normalize_language("en")
    assert setup.calls["target_language"] == mod.normalize_language("de")
    tts = next(p for p in FakeProvider.instances if isinstance(p, FakeTTS))
    assert tts.kwargs["target_language"] == mod.normalize_language("de")
    assert tts.kwargs["speaking_rate"] == 0.9
    assert tts.kwargs["timeout_seconds"] == 7.0


# the cuncks of the output audio per turn need to be put toghether to a one tunr output without pauses.
def test_output_audio_is_joined_without_pause(setup):
    result = run(setup, segment_pause_ms=0.0)
    assert duration(result.translated_audio) == pytest.approx(0.5)
    assert result.output_audio_duration_s == pytest.approx(0.5)


def test_ttfa_uses_first_audible_chunk_not_first_chunk(setup):
    result = run(setup)
    assert result.metadata["time_to_first_chunk_ms"] is not None
    assert result.time_to_first_audio_ms > result.metadata["time_to_first_chunk_ms"]
    assert (
        result.time_to_first_audio_ms - result.metadata["time_to_first_chunk_ms"] >= 15
    )


def test_pause_is_inserted_between_segments_and_in_tail_latency(setup):
    no_pause = run(setup, segment_pause_ms=0.0)
    pause = run(setup, segment_pause_ms=100.0)
    assert duration(pause.translated_audio) == pytest.approx(0.6)
    assert pause.metadata["segment_pause_ms"] == 100.0
    diff = pause.metadata["tail_latency_ms"] - no_pause.metadata["tail_latency_ms"]
    assert diff == pytest.approx(100.0, abs=40.0)


@pytest.mark.parametrize("value", [-1.0, 2001.0, math.nan, math.inf])
def test_invalid_pause_is_rejected(setup, value):
    with pytest.raises(ValueError, match="Segment pause"):
        mod.CascadeCandidate(segment_pause_ms=value)


# check the expected costs.
def test_usage_and_costs(setup):
    result = run(setup)
    usage = result.metadata["usage"]
    assert usage["stt"] == {"audio_seconds": 60.0}
    assert usage["mt"] == {"characters": len("Hello world")}  # final segments only
    assert usage["tts"]["characters"] == len("Hallo Welt") + len("Tschüss")
    assert usage["tts"]["audio_seconds"] == pytest.approx(0.5)
    expected = 0.016 + 11 * 20 / 1e6 + 17 * 30 / 1e6
    assert result.cost_usd == pytest.approx(expected)
    assert result.metadata["costs"]["complete"] is True


def test_cost_is_none_without_price_config(setup, monkeypatch):
    monkeypatch.setattr(mod, "load_price_config", lambda name: None)
    result = run(setup)
    assert result.cost_usd is None
    assert result.metadata["costs"] is None
    assert result.metadata["usage"]["stt"]["audio_seconds"] == 60.0


def test_skipped_segments_are_reported(setup):
    def with_skip(**kw):
        kw["on_skipped_segment"](stt_segment(3, "x"), "translation failed")
        return default_cascade(**kw)

    setup.behavior["cascade"] = with_skip
    meta = run(setup).metadata
    assert meta["skipped_segments"] == [
        {"segment_id": 3, "reason": "translation failed"}
    ]


# close provider connection
def test_providers_are_closed_after_success_and_after_error(setup):
    run(setup)
    assert len(FakeProvider.instances) == 3
    assert all(p.closed for p in FakeProvider.instances)
    FakeProvider.instances = []

    def boom(**kw):
        raise RuntimeError("stream failed")

    setup.behavior["cascade"] = boom
    with pytest.raises(RuntimeError, match="stream failed"):
        run(setup)
    assert len(FakeProvider.instances) == 3
    assert all(p.closed for p in FakeProvider.instances)


def test_missing_stt_metadata_raises(setup, monkeypatch):
    class NoMetadataSTT(FakeSTT):
        metadata = None

    monkeypatch.setattr(mod, "GoogleStreamingSTTProvider", NoMetadataSTT)
    with pytest.raises(RuntimeError, match="session metadata"):
        run(setup)
