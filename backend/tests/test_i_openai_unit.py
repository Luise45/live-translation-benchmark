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