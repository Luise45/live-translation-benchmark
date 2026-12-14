# live-translation-benchmark\backend\tests>  python3.14 -m pytest -v .\test_i_openai_unit.py

import base64
import json
import queue
import wave

import pytest
import websocket

from app.integrations import i_openai

RATE = 24000
AUDIO_OUT = bytes(range(200)) * 2


def b64(data):
    return base64.b64encode(data).decode()


def make_wav(path, frames=960):
    # Create a valid input file two chunks of 480 frames in the tests.

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames * 2))
    return path


class FakeWS:
    # Replays the server protocol instead of talking to the real API.

    def __init__(self, after_update=None, after_close=None):
        self.q = queue.Queue()
        self.sent = []
        self.close_calls = 0
        self.after_update = (
            after_update if after_update is not None else [{"type": "session.updated"}]
        )
        # server sends a final transcript and audio chunk before closing the session
        self.after_close = (
            after_close
            if after_close is not None
            else [
                {"type": "session.input_transcript.delta", "delta": "Hallo"},
                {"type": "session.output_transcript.delta", "delta": "Hello"},
                {"type": "session.output_audio.delta", "delta": b64(AUDIO_OUT)},
                {"type": "session.closed"},
            ]
        )
        self.put({"type": "session.created"})

    def put(self, item):
        self.q.put(json.dumps(item) if isinstance(item, dict) else item)

    def send(self, message):
        data = json.loads(message)
        self.sent.append(data)
        if data["type"] == "session.update":
            [self.put(i) for i in self.after_update]
        elif data["type"] == "session.close":
            [self.put(i) for i in self.after_close]

    def recv(self):
        try:
            item = self.q.get(timeout=2)
        except queue.Empty:
            raise websocket.WebSocketTimeoutException("timed out")
        if isinstance(item, Exception):
            raise item
        return item

    def abort(self):
        self.q.put(ConnectionError("aborted"))

    def close(self):
        self.close_calls += 1


@pytest.fixture(autouse=True)
def env(monkeypatch):
    # provides a fake api key
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(i_openai, "CHUNK_FRAMES", 480)


@pytest.fixture
# provides a function to run the translation with a fake websocket
def run(monkeypatch, tmp_path):
    def _run(fake=None, raises=None):
        fake = fake or FakeWS()
        calls = []

        def create_connection(url, **kw):
            calls.append((url, kw))
            if raises:
                raise raises
            return fake

        # replace the real websocket.create_connection with fake one
        monkeypatch.setattr(i_openai.websocket, "create_connection", create_connection)
        out = tmp_path / "out.wav"
        result = i_openai.translate(make_wav(tmp_path / "in.wav"), out, "de")
        return result, fake, calls, out

    return _run


# connecton setup and authentication
def test_connects_with_api_key_from_env(run):
    _, _, calls, _ = run()
    url, kw = calls[0]
    assert url.startswith("wss://api.openai.com/")
    assert kw["header"] == ["Authorization: Bearer sk-test"]


def test_missing_api_key_raises_before_connecting(run, monkeypatch):
    # wihtout a key the translat must fail before connecting to the server
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        run()


# the api key is not valid, the server will reject the connection with a 401 error
def test_invalid_key_rejected_with_401(run):
    exc = websocket.WebSocketBadStatusException("Handshake status 401", 401)
    with pytest.raises(websocket.WebSocketBadStatusException):
        run(raises=exc)


# Building and sending the request
def test_session_update_and_audio_chunks(run):
    _, fake, _, _ = run()

    # Message order: session.update first, session.close last.
    types = [m["type"] for m in fake.sent]
    assert types[0] == "session.update" and types[-1] == "session.close"


# processing the response events
def test_response_events_are_processed(run):
    (source, translation, latency), _, _, out = run()
    assert (source, translation) == ("Hallo", "Hello")
    assert latency["first_audio_latency_ms"] >= 0
    with wave.open(str(out), "rb") as w:
        assert w.readframes(w.getnframes()) == AUDIO_OUT


# Error cases are handled correctly
@pytest.mark.parametrize(
    "error",
    [
        {"code": "rate_limit_exceeded", "message": "Rate limit reached"},
        {"code": "server_error", "message": "boom"},
    ],
)
def test_error_event_raises(run, error):
    fake = FakeWS(after_update=[{"type": "error", "error": error}])
    with pytest.raises(RuntimeError, match=error["message"]):
        run(fake)


# Shutdown of connection is handled
def test_connection_closed_on_success_and_on_error(run):
    _, fake, _, _ = run()
    assert fake.close_calls == 1

    fake = FakeWS(after_update=[{"type": "error", "error": {"message": "x"}}])
    with pytest.raises(RuntimeError):
        run(fake)
    assert fake.close_calls == 1
