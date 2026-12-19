# Minimal integration tests against the real Google APIs.

# Run with: uv run pytest -m tests/test_google_integration.py

import importlib
import os

import pytest

pytestmark = pytest.mark.integration
CANDIDATE_MODULE = "app.candidates.c_cascade_google"
TEXT_EN = "Good morning. This is a short test."


# Only call the API if the google authentication was succesful.
def _has_credentials() -> bool:
    if os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        return True
    try:
        import google.auth

        google.auth.default()
        return True
    except Exception:
        return False


@pytest.fixture(autouse=True, scope="module")
def _require_credentials():
    if not _has_credentials():
        pytest.skip("no Google credentials (ADC / GOOGLE_APPLICATION_CREDENTIALS)")


@pytest.fixture(scope="module")
def english_wav(tmp_path_factory):
    # short english test(24 kHz, mono, PCM16).
    from app.integrations.i_googleC_tts import GoogleTTSProvider

    # not streaming option:
    tts = GoogleTTSProvider(target_language="en")
    try:
        wav = tts.synthesize(TEXT_EN)
    finally:
        # close client at error
        tts.close()

    path = tmp_path_factory.mktemp("google_it") / "en.wav"
    path.write_bytes(wav)
    return path


# testing translation together with the following tts.
def test_translate_then_streaming_tts():
    from app.integrations.i_googleC_translate import GoogleTranslationProvider
    from app.integrations.i_googleC_tts import GoogleTTSProvider

    translator = GoogleTranslationProvider()
    tts = GoogleTTSProvider(target_language="de")
    try:
        text = translator.translate(
            "Good morning", source_language="en", target_language="de"
        )
        assert text.strip()
        chunks: list[bytes] = []
        wav = tts.synthesize_stream(text, on_chunk=chunks.append)
        assert chunks
        assert wav[:4] == b"RIFF"
    finally:
        translator.close()
        tts.close()


def test_streaming_stt_recognizes_speech(english_wav):
    import threading
    import time

    from app.integrations.i_googleC_stt import GoogleStreamingSTTProvider

    # speech to text is also streaming. Optional is non streaming. Perf counter for latency.
    stt = GoogleStreamingSTTProvider()
    segments = []
    try:
        stt.stream(
            english_wav,
            segments.append,
            started_at=time.perf_counter(),
            source_language="en",
            cancel_event=threading.Event(),
        )
    finally:
        stt.close()

    finals = [s for s in segments if s.is_final]
    assert finals, "no final STT segment received"
    assert "morning" in " ".join(s.text for s in finals).lower()
    assert stt.metadata.audio_finished_at_seconds is not None
    assert stt.metadata.request_id


def test_cascade_candidate_end_to_end(english_wav):
    import wave
    from io import BytesIO

    candidate_module = importlib.import_module(CANDIDATE_MODULE)
    result = candidate_module.CascadeCandidate().translate(english_wav, "en", "de")

    assert result.source_transcript
    assert result.translated_transcript
    assert result.translated_audio[:4] == b"RIFF"
    with wave.open(BytesIO(result.translated_audio), "rb") as audio:
        assert audio.getnframes() > 0
    assert result.time_to_first_audio_ms is not None
    assert result.time_to_first_audio_ms > 0
    assert result.metadata["tts_streaming"] is True
    # determine the metadata output
    usage = result.metadata["usage"]
    assert usage["stt"]["audio_seconds"] > 0
    assert usage["mt"]["characters"] > 0
    assert usage["tts"]["characters"] > 0
    if result.metadata["costs"]:
        assert result.cost_usd is not None and result.cost_usd > 0
