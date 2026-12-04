"""ElevenLabs contract tests without provider requests."""

from io import BytesIO
import wave

import pytest
import requests

from app.integrations import i_elevenlabs


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setenv("ELEVEN_API_KEY", "test-key")
    monkeypatch.setenv("VOICE_ID", "legacy-voice")
    monkeypatch.delenv("ELEVENLABS_VOICE_ID", raising=False)
    created = []

    class Session:
        def __init__(self):
            self.headers = {}
            self.calls = []
            self.closed = False
            self.status = 200
            self.body = b"\x01\x00\x02\x00"
            created.append(self)

        def post(self, url, **kwargs):
            assert not self.closed
            self.calls.append((url, kwargs))
            response = requests.Response()
            response.status_code = self.status
            response._content = self.body
            return response

        def close(self):
            self.closed = True

    monkeypatch.setattr(i_elevenlabs.requests, "Session", Session)
    return created


def test_wav_language_timeout_and_session_reuse(sessions):
    with i_elevenlabs.ElevenLabsTTSProvider(target_language="EN-US", timeout_seconds=7) as provider:
        first = provider.synthesize("Hello")
        provider.synthesize("Again")
        assert provider.audio_format == "wav"
    assert len(sessions) == 1
    session = sessions[0]
    assert session.closed
    assert session.headers["xi-api-key"] == "test-key"
    assert len(session.calls) == 2
    url, options = session.calls[0]
    assert url.endswith("/text-to-speech/legacy-voice")
    assert options == {
        "params": {"output_format": "pcm_24000"},
        "json": {"text": "Hello", "model_id": "eleven_flash_v2_5", "language_code": "en"},
        "headers": {"Accept": "application/octet-stream"},
        "timeout": 7, "allow_redirects": False,
    }
    with wave.open(BytesIO(first), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 24000)
        assert audio.getnframes() == 2
        assert audio.readframes(2) == session.body
    provider.close()  # Idempotent.
    with pytest.raises(RuntimeError, match="closed"):
        provider.synthesize("Hello")


def test_new_voice_variable_takes_precedence(monkeypatch, sessions):
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "preferred-voice")
    with i_elevenlabs.ElevenLabsTTSProvider(target_language="ru") as provider:
        provider.synthesize("Text")
    assert sessions[0].calls[0][0].endswith("/preferred-voice")
    assert sessions[0].calls[0][1]["json"]["language_code"] == "ru"


def test_legacy_mp3_api_and_file_output(sessions, tmp_path):
    target = tmp_path / "audio" / "segment.mp3"
    assert i_elevenlabs.synthesize_mp3("Hello", str(target)) == str(target)
    assert target.read_bytes() == sessions[0].body
    assert sessions[0].calls[0][1]["params"] == {"output_format": "mp3_44100_128"}
    assert "language_code" not in sessions[0].calls[0][1]["json"]
    assert sessions[0].closed


def test_empty_text_does_not_send_request(sessions):
    with i_elevenlabs.ElevenLabsTTSProvider() as provider:
        with pytest.raises(ValueError, match="empty"):
            provider.synthesize("  ")
    assert sessions[0].calls == []


@pytest.mark.parametrize("body", [b"", b"\x01"])
def test_invalid_audio_is_rejected_and_session_closed(sessions, body):
    with pytest.raises((ValueError, RuntimeError)):
        with i_elevenlabs.ElevenLabsTTSProvider() as provider:
            sessions[0].body = body
            provider.synthesize("Hello")
    assert sessions[0].closed


def test_http_error_is_safe_and_session_closed(sessions):
    with pytest.raises(RuntimeError, match="HTTP 429.*quota_exceeded") as caught:
        with i_elevenlabs.ElevenLabsTTSProvider() as provider:
            sessions[0].status = 429
            sessions[0].body = b'{"detail":{"status":"quota_exceeded","message":"private secret"}}'
            provider.synthesize("Hello")
    assert "private" not in str(caught.value)
    assert sessions[0].closed


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeout_is_rejected_without_session(sessions, timeout):
    with pytest.raises(ValueError, match="timeout"):
        i_elevenlabs.ElevenLabsTTSProvider(timeout_seconds=timeout)
    assert not sessions


def test_missing_voice_fails_before_session(monkeypatch, sessions):
    monkeypatch.delenv("VOICE_ID")
    with pytest.raises(RuntimeError, match="ELEVENLABS_VOICE_ID"):
        i_elevenlabs.ElevenLabsTTSProvider()
    assert not sessions


def test_connection_failure_closes_session(monkeypatch, sessions):
    with pytest.raises(requests.Timeout):
        with i_elevenlabs.ElevenLabsTTSProvider() as provider:
            def fail(*args, **kwargs):
                raise requests.Timeout("simulated timeout")
            monkeypatch.setattr(sessions[0], "post", fail)
            provider.synthesize("Hello")
    assert sessions[0].closed
