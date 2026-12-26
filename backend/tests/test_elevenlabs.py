"""ElevenLabs contract tests without provider requests."""

import os
import wave
from io import BytesIO

import pytest
import requests

from app.integrations import i_elevenlabs


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setenv("ELEVEN_API_KEY", "test-key")
    monkeypatch.setenv("VOICE_ID", "legacy-voice")
    monkeypatch.delenv("ELEVENLABS_VOICE_ID", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_URL", raising=False)
    for name in [
        name for name in os.environ if name.startswith("ELEVENLABS_VOICE_ID_")
    ]:
        monkeypatch.delenv(name)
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
            response._content_consumed = True
            return response

        def get(self, url, **kwargs):
            assert not self.closed
            self.calls.append((url, kwargs))
            response = requests.Response()
            response.status_code = self.status
            response._content = b""
            response._content_consumed = True
            return response

        def close(self):
            self.closed = True

    monkeypatch.setattr(i_elevenlabs.requests, "Session", Session)
    return created


def test_wav_language_timeout_and_session_reuse(sessions):
    with i_elevenlabs.ElevenLabsTTSProvider(
        target_language="EN-US", timeout_seconds=7
    ) as provider:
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
        "json": {
            "text": "Hello",
            "model_id": "eleven_flash_v2_5",
            "language_code": "en",
        },
        "headers": {"Accept": "application/octet-stream"},
        "timeout": 7,
        "allow_redirects": False,
    }
    with wave.open(BytesIO(first), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (
            1,
            2,
            24000,
        )
        assert audio.getnframes() == 2
        assert audio.readframes(2) == session.body
    provider.close()  # Idempotent.
    with pytest.raises(RuntimeError, match="closed"):
        provider.synthesize("Hello")


def test_default_api_url_is_the_global_host(sessions):
    with i_elevenlabs.ElevenLabsTTSProvider() as provider:
        provider.synthesize("Hello")
    assert (
        sessions[0].calls[0][0]
        == "https://api.elevenlabs.io/v1/text-to-speech/legacy-voice"
    )


def test_api_url_comes_from_env(monkeypatch, sessions):
    monkeypatch.setenv("ELEVENLABS_API_URL", "https://api.eu.residency.elevenlabs.io/")
    with i_elevenlabs.ElevenLabsTTSProvider() as provider:
        provider.synthesize_stream("Hello", on_chunk=lambda chunk: None)
    assert sessions[0].calls[0][0] == (
        "https://api.eu.residency.elevenlabs.io/v1/text-to-speech/legacy-voice/stream"
    )


def test_api_url_without_https_is_rejected_before_session(monkeypatch, sessions):
    monkeypatch.setenv("ELEVENLABS_API_URL", "http://api.elevenlabs.io")
    with pytest.raises(ValueError, match="ELEVENLABS_API_URL"):
        i_elevenlabs.ElevenLabsTTSProvider()
    assert sessions == []


def test_new_voice_variable_takes_precedence(monkeypatch, sessions):
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "preferred-voice")
    with i_elevenlabs.ElevenLabsTTSProvider(target_language="ru") as provider:
        provider.synthesize("Text")
    assert sessions[0].calls[0][0].endswith("/preferred-voice")
    assert sessions[0].calls[0][1]["json"]["language_code"] == "ru"


def test_target_language_voice_takes_precedence(monkeypatch, sessions):
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "default-voice")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID_DE", "german-voice")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID_EN", "english-voice")
    with i_elevenlabs.ElevenLabsTTSProvider(target_language="de") as provider:
        provider.synthesize("Hallo")
    with i_elevenlabs.ElevenLabsTTSProvider(target_language="en-US") as provider:
        provider.synthesize("Hello")
    with i_elevenlabs.ElevenLabsTTSProvider(target_language="fr") as provider:
        provider.synthesize("Bonjour")
    assert [s.calls[0][0].rsplit("/", 1)[-1] for s in sessions] == [
        "german-voice",
        "english-voice",
        "default-voice",
    ]


def test_speed_is_sent_only_when_changed(sessions):
    with i_elevenlabs.ElevenLabsTTSProvider(
        target_language="de", speed=0.9
    ) as provider:
        provider.synthesize("Hallo")
    assert sessions[0].calls[0][1]["json"]["voice_settings"] == {"speed": 0.9}
    with pytest.raises(ValueError, match="speed"):
        i_elevenlabs.ElevenLabsTTSProvider(speed=1.3)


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
            sessions[
                0
            ].body = (
                b'{"detail":{"status":"quota_exceeded","message":"private secret"}}'
            )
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


@pytest.mark.parametrize("mode", ["ok", "read_error", "callback_error", "odd", "empty"])
def test_http_stream_emits_before_eof_and_closes_response(sessions, monkeypatch, mode):
    emitted = []
    closed = []
    exhausted = []

    class Response:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        @property
        def content(self):
            raise AssertionError("Streaming must not buffer response.content")

        def iter_content(self, chunk_size):
            assert chunk_size == 1024
            if mode == "empty":
                return
            yield b"\x01"
            yield b""
            yield b"\x00\x02"
            assert emitted == [b"\x01\x00"]
            if mode == "read_error":
                raise requests.ConnectionError("simulated interruption")
            if mode != "odd":
                yield b"\x00"
            exhausted.append(True)

    def receive(chunk):
        assert not exhausted
        emitted.append(chunk)
        if mode == "callback_error":
            raise RuntimeError("consumer failed")

    with i_elevenlabs.ElevenLabsTTSProvider(target_language="de") as provider:

        def post(url, **options):
            assert url.endswith("/stream")
            assert options["stream"] is True
            assert options["json"]["language_code"] == "de"
            return Response()

        monkeypatch.setattr(sessions[0], "post", post)
        if mode == "ok":
            result = provider.synthesize_stream("Hallo", on_chunk=receive)
            with wave.open(BytesIO(result), "rb") as audio:
                assert audio.readframes(2) == b"\x01\x00\x02\x00"
        else:
            with pytest.raises((RuntimeError, ValueError, requests.ConnectionError)):
                provider.synthesize_stream("Hallo", on_chunk=receive)
    assert closed == [True]
    assert sessions[0].closed


@pytest.mark.parametrize("language", ["bn", "et", "BN-BD", "et-EE"])
def test_unsupported_flash_languages_fail_before_http(sessions, language):
    with pytest.raises(ValueError, match="not supported"):
        i_elevenlabs.ElevenLabsTTSProvider(target_language=language)
    assert sessions == []


@pytest.mark.parametrize("language", ["ar", "en", "ru", "tr", "es", "fr", "de"])
def test_benchmark_flash_languages_are_accepted(sessions, language):
    with i_elevenlabs.ElevenLabsTTSProvider(target_language=language):
        pass
    assert sessions[0].calls == []


@pytest.mark.parametrize("status", [200, 401])
def test_warm_up_requests_the_model_list_and_ignores_the_status(sessions, status):
    with i_elevenlabs.ElevenLabsTTSProvider() as provider:
        sessions[0].status = status
        provider.warm_up()
    assert sessions[0].calls == [
        (
            "https://api.elevenlabs.io/v1/models",
            {"timeout": 10.0, "allow_redirects": False},
        )
    ]


def test_warm_up_after_close_is_rejected(sessions):
    provider = i_elevenlabs.ElevenLabsTTSProvider()
    provider.close()
    with pytest.raises(RuntimeError, match="closed"):
        provider.warm_up()


def test_voice_id_is_exposed(monkeypatch, sessions):
    monkeypatch.setenv("ELEVENLABS_VOICE_ID_DE", "german-voice")
    with i_elevenlabs.ElevenLabsTTSProvider(target_language="de") as provider:
        assert provider.voice_id == "german-voice"
