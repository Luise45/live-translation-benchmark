"""Azure Live Interpreter tests with a fake Speech SDK; no provider requests."""

from io import BytesIO
from types import SimpleNamespace
import wave

import pytest

from app.integrations import i_azure_live_interpreter as azure


class Signal:
    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def emit(self, event):
        for handler in self.handlers:
            handler(event)


class Done:
    def get(self):
        return None


def wav_chunk(samples: bytes, rate: int = 16000) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples)
    return buffer.getvalue()


def fake_sdk(scenario):
    """Build a minimal Speech SDK stand-in that replays the scenario when input ends."""
    sdk = SimpleNamespace(
        ResultReason=SimpleNamespace(TranslatedSpeech="translated"),
        CancellationReason=SimpleNamespace(Error="error", EndOfStream="eos"),
        PropertyId=SimpleNamespace(SpeechServiceConnection_AutoDetectSourceLanguageResult="lang"),
        created={},
    )

    class Config:
        def __init__(self, subscription, endpoint):
            sdk.created["config"] = self
            self.subscription, self.endpoint, self.targets, self.voice_name = subscription, endpoint, [], None

        def add_target_language(self, language):
            self.targets.append(language)

    class Stream:
        def __init__(self, stream_format):
            self.written, self.closed = [], False
            sdk.created["stream"] = self

        def write(self, data):
            self.written.append(data)

        def close(self):
            self.closed = True
            scenario(sdk.created["recognizer"])

    class Recognizer:
        def __init__(self, translation_config, audio_config, auto_detect_source_language_config):
            sdk.created["recognizer"] = self
            self.recognized, self.synthesizing = Signal(), Signal()
            self.canceled, self.session_stopped = Signal(), Signal()
            self.stopped = False

        def start_continuous_recognition_async(self):
            return Done()

        def stop_continuous_recognition_async(self):
            self.stopped = True
            return Done()

    sdk.translation = SimpleNamespace(SpeechTranslationConfig=Config, TranslationRecognizer=Recognizer)
    sdk.languageconfig = SimpleNamespace(AutoDetectSourceLanguageConfig=lambda: "auto")
    sdk.audio = SimpleNamespace(
        AudioStreamFormat=lambda **kwargs: kwargs,
        PushAudioInputStream=Stream,
        AudioConfig=lambda stream: stream,
    )
    return sdk


def recognized(text, translation, target="de"):
    return SimpleNamespace(result=SimpleNamespace(
        reason="translated", text=text, translations={target: translation}, properties={"lang": "en-US"}))


def synthesized(audio):
    return SimpleNamespace(result=SimpleNamespace(audio=audio))


def test_translate_collects_transcripts_audio_and_first_audible_chunk(monkeypatch):
    def scenario(recognizer):
        recognizer.recognized.emit(recognized("Hello.", "Hallo."))
        recognizer.synthesizing.emit(synthesized(wav_chunk(b"\x01\x00" * 160)))  # Silent.
        recognizer.synthesizing.emit(synthesized(wav_chunk(b"\xe8\x03" * 160)))  # Audible.
        recognizer.synthesizing.emit(synthesized(b""))  # End marker.
        recognizer.session_stopped.emit(None)

    sdk = fake_sdk(scenario)
    monkeypatch.setattr(azure, "_sdk", lambda: sdk)

    result = azure.translate(b"\x00\x00" * 3200, "de-DE", key="k", endpoint="wss://e",
                             sleep=lambda seconds: None)

    config = sdk.created["config"]
    assert (config.subscription, config.endpoint, config.targets, config.voice_name) == (
        "k", "wss://e", ["de"], "personal-voice")
    assert len(sdk.created["stream"].written) == 2  # 200 ms in 100 ms chunks.
    assert sdk.created["recognizer"].stopped
    assert result["source_transcript"] == "Hello."
    assert result["translated_transcript"] == "Hallo."
    assert result["detected_source_languages"] == ["en-US"]
    assert result["audio_pcm16"] == b"\x01\x00" * 160 + b"\xe8\x03" * 160
    assert result["output_sample_rate"] == 16000
    timing = result["timing"]
    assert timing["input_start"] <= timing["first_audio"] <= timing["first_audible_audio"]


def test_each_chunk_is_sent_after_its_real_time_interval(monkeypatch):
    def scenario(recognizer):
        recognizer.session_stopped.emit(None)

    sdk = fake_sdk(scenario)
    monkeypatch.setattr(azure, "_sdk", lambda: sdk)
    chunks_written_before_sleep = []

    def sleep(seconds):
        chunks_written_before_sleep.append(len(sdk.created["stream"].written))

    azure.translate(b"\x00\x00" * 3200, "de", key="k", endpoint="wss://e", sleep=sleep)

    assert chunks_written_before_sleep == [0, 1]


def test_canceled_error_raises_without_details(monkeypatch):
    def scenario(recognizer):
        recognizer.canceled.emit(SimpleNamespace(
            reason="error", error_code="AuthenticationFailure", error_details="private key detail"))

    monkeypatch.setattr(azure, "_sdk", lambda: fake_sdk(scenario))
    with pytest.raises(RuntimeError) as caught:
        azure.translate(b"\x00\x00" * 1600, "en", key="k", endpoint="wss://e", sleep=lambda s: None)
    assert "AuthenticationFailure" in str(caught.value)
    assert "private" not in str(caught.value)


def test_missing_session_end_times_out(monkeypatch):
    monkeypatch.setattr(azure, "_sdk", lambda: fake_sdk(lambda recognizer: None))
    with pytest.raises(TimeoutError):
        azure.translate(b"\x00\x00" * 1600, "en", key="k", endpoint="wss://e",
                        timeout_seconds=0.01, sleep=lambda s: None)


def test_raw_pcm_chunks_use_default_rate_and_zh_maps_to_hans():
    assert azure._pcm_from_chunk(b"\x01\x00") == (b"\x01\x00", 16000)
    assert azure._pcm_from_chunk(wav_chunk(b"\x01\x00", 24000)) == (b"\x01\x00", 24000)
    assert azure.target_language_code("zh-CN") == "zh-Hans"
    assert azure.target_language_code("EN-US") == "en"


def test_empty_input_is_rejected_before_sdk(monkeypatch):
    monkeypatch.setattr(azure, "_sdk", lambda: pytest.fail("SDK must not be used"))
    with pytest.raises(ValueError):
        azure.translate(b"", "de", key="k", endpoint="wss://e")


def test_candidate_returns_wav_and_timings(tmp_path, monkeypatch):
    from app.candidates import c_azure_live_interpreter as candidate_module

    monkeypatch.setattr(candidate_module, "_load_env", lambda: None)
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-key")
    monkeypatch.setenv("AZURE_SPEECH_ENDPOINT", "wss://example")
    for name in [n for n in __import__("os").environ if n.startswith("AZURE_SPEECH_VOICE")]:
        monkeypatch.delenv(name)
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(wav_chunk(b"\x00\x00" * 24000, 24000))  # 1 s at 24 kHz.
    calls = []

    def fake_translate(pcm, target, *, key, endpoint, voice_name):
        calls.append((len(pcm), target, key, endpoint, voice_name))
        return {
            "source_transcript": "Hello.", "translated_transcript": "Hallo.",
            "detected_source_languages": ["en-US"], "target_language": "de",
            "audio_pcm16": b"\xe8\x03" * 16000, "output_sample_rate": 16000, "audio_chunks": 1,
            "timing": {"input_start": 10.0, "input_end": 11.0, "first_audio": 10.4,
                       "first_audible_audio": 10.5, "last_audio": 11.2},
        }

    monkeypatch.setattr(azure, "translate", fake_translate)
    result = candidate_module.AzureLiveInterpreterCandidate().translate(audio_path, "en", "de")

    assert calls == [(32000, "de", "test-key", "wss://example", "personal-voice")]
    assert result.architecture == "s2s"
    assert result.translated_transcript == "Hallo."
    assert result.time_to_first_audio_ms == pytest.approx(500.0)
    assert result.metadata["time_to_first_chunk_ms"] == pytest.approx(400.0)
    assert result.metadata["completion_lag_ms"] == pytest.approx(200.0)
    assert result.input_audio_duration_s == pytest.approx(1.0)
    assert result.output_audio_duration_s == pytest.approx(1.0)
    with wave.open(BytesIO(result.translated_audio), "rb") as audio:
        assert audio.getframerate() == 16000
    assert result.metadata["usage"]["input_audio"]["audio_seconds"] == pytest.approx(1.0)
    assert result.metadata["usage"]["output_audio"]["audio_seconds"] == pytest.approx(1.0)
    stages = result.metadata["costs"]["stages"]
    assert stages["input_audio"]["cost"] == pytest.approx(1.00 / 3600)
    assert stages["output_audio"]["cost"] == pytest.approx(1.50 / 3600)
    assert result.cost_usd == pytest.approx(2.50 / 3600)


def test_voice_per_target_language(monkeypatch):
    from app.candidates.c_azure_live_interpreter import voice_for

    for name in [n for n in __import__("os").environ if n.startswith("AZURE_SPEECH_VOICE")]:
        monkeypatch.delenv(name)
    assert voice_for("de") == "personal-voice"
    monkeypatch.setenv("AZURE_SPEECH_VOICE", "default-voice")
    monkeypatch.setenv("AZURE_SPEECH_VOICE_DE", "de-DE-KatjaNeural")
    assert voice_for("de-DE") == "de-DE-KatjaNeural"
    assert voice_for("en") == "default-voice"


def test_candidate_requires_azure_credentials(tmp_path, monkeypatch):
    from app.candidates import c_azure_live_interpreter as candidate_module

    monkeypatch.setattr(candidate_module, "_load_env", lambda: None)
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    audio_path = tmp_path / "input.wav"
    audio_path.write_bytes(wav_chunk(b"\x00\x00" * 160))
    with pytest.raises(RuntimeError, match="AZURE_SPEECH_KEY"):
        candidate_module.AzureLiveInterpreterCandidate().translate(audio_path, "en", "de")


def test_azure_is_registered_in_runner():
    from app.benchmark import runner

    assert runner.CANDIDATES["azure_live_interpreter"] == (
        "app.candidates.c_azure_live_interpreter", "AzureLiveInterpreterCandidate")
