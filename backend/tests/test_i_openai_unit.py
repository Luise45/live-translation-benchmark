"""Unit-Tests für i_openai.py

Ausführen:   pytest -v test_i_openai.py
"""
import base64
import json
import queue
import wave
from pathlib import Path

import pytest
import websocket

from app.integrations import i_openai

TEST_CHUNK_FRAMES = 480 
RATE = 24000
AUDIO_OUT = bytes(range(200)) * 2  

# Hilfsfunktionen 
def make_pcm(frames: int) -> bytes:
    return bytes((i * 7) % 256 for i in range(frames * 2))


def make_wav(path: Path, pcm: bytes, rate: int = RATE, channels: int = 1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return path


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def audio_delta(data: bytes = AUDIO_OUT, **extra) -> dict:
    return {"type": "session.output_audio.delta", "delta": b64(data), **extra}

# predefined output events
def default_output_events() -> list:
    return [
        {"type": "session.input_transcript.delta", "delta": "Hallo "},
        {"type": "session.input_transcript.delta", "delta": "Welt"},
        {"type": "session.output_transcript.delta", "delta": "Hello "},
        audio_delta(AUDIO_OUT[:200]),
        {"type": "session.output_transcript.delta", "delta": "world"},
        audio_delta(AUDIO_OUT[200:]),
    ]

# websocket mock
class FakeWebSocket:
    def __init__(self, after_update=None, after_close=None,
                 send_error=None, send_error_on="session.input_audio_buffer.append",
                 close_event=True):
        self.q = queue.Queue()
        self.sent = []
        self.closed = False
        self.aborted = False
        self.close_calls = 0
        self.after_update = (after_update if after_update is not None
                             else [{"type": "session.updated"}])
        self.after_close = (after_close if after_close is not None
                            else default_output_events())
        self.close_event = close_event
        self.send_error = send_error
        self.send_error_on = send_error_on
        self.q.put(json.dumps({"type": "session.created"}))

    def _enqueue(self, item):
        self.q.put(json.dumps(item) if isinstance(item, dict) else item)

    def send(self, message):
        if self.closed:
            raise websocket.WebSocketConnectionClosedException("closed")
        data = json.loads(message)
        if self.send_error is not None and data["type"] == self.send_error_on:
            raise self.send_error
        self.sent.append(data)
        if data["type"] == "session.update":
            for item in self.after_update:
                self._enqueue(item)
        elif data["type"] == "session.close":
            for item in self.after_close:
                self._enqueue(item)
            if self.close_event:
                self._enqueue({"type": "session.closed"})

    def recv(self):
        try:
            item = self.q.get(timeout=5)
        except queue.Empty:
            raise websocket.WebSocketTimeoutException("timed out")
        if isinstance(item, Exception):
            raise item
        return item

    def abort(self):
        self.aborted = True
        self.q.put(ConnectionError("aborted"))

    def close(self):
        self.close_calls += 1
        self.closed = True

    def sent_of(self, event_type):
        return [m for m in self.sent if m["type"] == event_type]

@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(i_openai, "CHUNK_FRAMES", TEST_CHUNK_FRAMES)


@pytest.fixture
def install_ws(monkeypatch):
    """Ersetzt websocket.create_connection durch eine Fake-Instanz."""
    def _install(fake=None, raises=None):
        calls = []

        def create_connection(url, **kwargs):
            calls.append((url, kwargs))
            if raises is not None:
                raise raises
            return fake

        monkeypatch.setattr(i_openai.websocket, "create_connection", create_connection)
        return calls
    return _install


@pytest.fixture
def wav_in(tmp_path):
    return make_wav(tmp_path / "in.wav", make_pcm(1200))  # 3 Chunks: 480/480/240


@pytest.fixture
def wav_out(tmp_path):
    return tmp_path / "out.wav"


# connection and auth tests
class TestConnectionAndAuth:
    def test_connects_with_url_bearer_header_and_timeout(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket()
        calls = install_ws(fake)

        i_openai.translate(wav_in, wav_out, "en")

        assert len(calls) == 1
        url, kwargs = calls[0]
        assert url == "wss://api.openai.com/v1/realtime/translations?model=gpt-realtime-translate"
        assert url.startswith("wss://")
        assert kwargs["header"] == ["Authorization: Bearer sk-test"]
        assert kwargs["timeout"] == 60

    def test_missing_api_key_raises_before_connecting(self, monkeypatch, install_ws, wav_in, wav_out):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        calls = install_ws(FakeWebSocket())

        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            i_openai.translate(wav_in, wav_out)
        assert calls == []

    def test_empty_api_key_is_treated_as_missing(self, monkeypatch, install_ws, wav_in, wav_out):
        monkeypatch.setenv("OPENAI_API_KEY", "")
        calls = install_ws(FakeWebSocket())

        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            i_openai.translate(wav_in, wav_out)
        assert calls == []

    def test_invalid_key_rejected_on_handshake(self, install_ws, wav_in, wav_out):
        exc = websocket.WebSocketBadStatusException("Handshake status 401 Unauthorized", 401)
        install_ws(raises=exc)

        with pytest.raises(websocket.WebSocketBadStatusException) as info:
            i_openai.translate(wav_in, wav_out)
        assert info.value.status_code == 401

    def test_invalid_key_error_event_from_server(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[
            {"type": "error", "error": {"code": "invalid_api_key",
                                        "message": "Incorrect API key provided"}}])
        install_ws(fake)

        with pytest.raises(RuntimeError, match="OpenAI: Incorrect API key provided"):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed

# input validation tests
class TestInputValidation:
    def test_same_input_and_output_path(self, install_ws, wav_in):
        calls = install_ws(FakeWebSocket())
        with pytest.raises(ValueError, match="must be different"):
            i_openai.translate(wav_in, wav_in)
        assert calls == []

    @pytest.mark.parametrize("rate,channels", [(16000, 1), (48000, 1), (24000, 2)])
    def test_wrong_audio_format(self, tmp_path, install_ws, wav_out, rate, channels):
        bad = make_wav(tmp_path / "bad.wav", make_pcm(480 * channels), rate, channels)
        calls = install_ws(FakeWebSocket())
        with pytest.raises(ValueError, match="24 kHz, mono, PCM16"):
            i_openai.translate(bad, wav_out)
        assert calls == []

    def test_empty_recording(self, tmp_path, install_ws, wav_out):
        empty = make_wav(tmp_path / "empty.wav", b"")
        calls = install_ws(FakeWebSocket())
        with pytest.raises(ValueError, match="empty"):
            i_openai.translate(empty, wav_out)
        assert calls == []

    def test_missing_input_file(self, tmp_path, install_ws, wav_out):
        install_ws(FakeWebSocket())
        with pytest.raises(FileNotFoundError):
            i_openai.translate(tmp_path / "nope.wav", wav_out)