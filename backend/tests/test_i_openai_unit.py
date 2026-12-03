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


class TestRequest:
    def test_session_update_contains_config(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket()
        install_ws(fake)

        i_openai.translate(wav_in, wav_out, "de")

        update = fake.sent_of("session.update")
        assert len(update) == 1
        audio_cfg = update[0]["session"]["audio"]
        assert audio_cfg["input"]["transcription"]["model"] == "gpt-realtime-whisper"
        assert audio_cfg["output"]["language"] == "de"

    def test_default_target_language_is_english(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket()
        install_ws(fake)
        i_openai.translate(wav_in, wav_out)
        assert fake.sent_of("session.update")[0]["session"]["audio"]["output"]["language"] == "en"

    def test_audio_is_sent_in_chunks_and_complete(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket()
        install_ws(fake)

        i_openai.translate(wav_in, wav_out)

        appends = fake.sent_of("session.input_audio_buffer.append")
        chunks = [base64.b64decode(m["audio"]) for m in appends]
        assert [len(c) for c in chunks] == [480 * 2, 480 * 2, 240 * 2]
        assert b"".join(chunks) == make_pcm(1200)

    def test_message_order_update_then_audio_then_close(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket()
        install_ws(fake)

        i_openai.translate(wav_in, wav_out)

        types = [m["type"] for m in fake.sent]
        assert types[0] == "session.update"
        assert types[-1] == "session.close"
        assert set(types[1:-1]) == {"session.input_audio_buffer.append"}
        assert types.count("session.close") == 1

    def test_audio_is_paced_in_realtime(self, install_ws, tmp_path, wav_out, monkeypatch):
        """3 Chunks à 20 ms dürfen nicht sofort, sondern müssen zeitlich gestreckt gesendet werden."""
        pcm = make_pcm(TEST_CHUNK_FRAMES * 5)  
        src = make_wav(tmp_path / "in.wav", pcm)
        fake = FakeWebSocket()
        install_ws(fake)

        import time
        t0 = time.perf_counter()
        i_openai.translate(src, wav_out)
        elapsed = time.perf_counter() - t0

        assert elapsed >= 0.08  

class TestResponseHandling:
    def test_returns_transcripts_and_latency(self, install_ws, wav_in, wav_out):
        install_ws(FakeWebSocket())

        source, translation, latency = i_openai.translate(wav_in, wav_out)

        assert source == "Hallo Welt"
        assert translation == "Hello world"
        assert set(latency) == {"first_audio_latency_ms", "completion_lag_ms",
                                "input_duration_seconds"}
        assert latency["first_audio_latency_ms"] is not None
        assert latency["first_audio_latency_ms"] >= 0
        assert latency["completion_lag_ms"] is not None
        assert latency["input_duration_seconds"] == pytest.approx(1200 / RATE, abs=1e-3)

    def test_output_wav_written_with_all_audio_deltas(self, install_ws, wav_in, wav_out):
        install_ws(FakeWebSocket())

        i_openai.translate(wav_in, wav_out)

        with wave.open(str(wav_out), "rb") as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, RATE)
            assert w.readframes(w.getnframes()) == AUDIO_OUT

    def test_unknown_events_are_ignored(self, install_ws, wav_in, wav_out):
        events = [{"type": "session.something.new", "foo": "bar"}] + default_output_events()
        install_ws(FakeWebSocket(after_close=events))

        source, translation, _ = i_openai.translate(wav_in, wav_out)
        assert (source, translation) == ("Hallo Welt", "Hello world")

    def test_empty_audio_delta_is_skipped(self, install_ws, wav_in, wav_out):
        events = [{"type": "session.output_audio.delta", "delta": ""},
                  audio_delta(AUDIO_OUT)]
        install_ws(FakeWebSocket(after_close=events))

        i_openai.translate(wav_in, wav_out)
        with wave.open(str(wav_out), "rb") as w:
            assert w.readframes(w.getnframes()) == AUDIO_OUT

    def test_only_empty_audio_deltas_raises(self, install_ws, wav_in, wav_out):
        events = [{"type": "session.output_audio.delta", "delta": ""}]
        install_ws(FakeWebSocket(after_close=events))

        with pytest.raises(RuntimeError, match="without translated audio"):
            i_openai.translate(wav_in, wav_out)
        assert not wav_out.exists()

    def test_no_output_audio_raises_and_writes_no_file(self, install_ws, wav_in, wav_out):
        events = [{"type": "session.output_transcript.delta", "delta": "Hello"}]
        install_ws(FakeWebSocket(after_close=events))

        with pytest.raises(RuntimeError, match="without translated audio"):
            i_openai.translate(wav_in, wav_out)
        assert not wav_out.exists()

    @pytest.mark.parametrize("extra", [
        {"sample_rate": 16000},
        {"channels": 2},
        {"format": "g711_ulaw"},
    ])
    def test_unexpected_audio_format_raises(self, install_ws, wav_in, wav_out, extra):
        install_ws(FakeWebSocket(after_close=[audio_delta(**extra)]))

        with pytest.raises(RuntimeError, match="unexpected audio format"):
            i_openai.translate(wav_in, wav_out)

    def test_explicit_matching_audio_format_is_accepted(self, install_ws, wav_in, wav_out):
        events = [audio_delta(sample_rate=RATE, channels=1, format="pcm16")]
        install_ws(FakeWebSocket(after_close=events))
        i_openai.translate(wav_in, wav_out)
        assert wav_out.exists()

    def test_invalid_base64_audio_raises(self, install_ws, wav_in, wav_out):
        events = [{"type": "session.output_audio.delta", "delta": "%%%not-base64%%%"}]
        install_ws(FakeWebSocket(after_close=events))

        with pytest.raises(ValueError):  # binascii.Error ist ein ValueError
            i_openai.translate(wav_in, wav_out)

    def test_receive_loop_ends_on_session_closed(self, install_ws, wav_in, wav_out):
        """Nach session.closed wird nichts mehr gelesen; die Queue darf Reste enthalten."""
        fake = FakeWebSocket()
        install_ws(fake)
        i_openai.translate(wav_in, wav_out)
        assert fake.closed



class TestErrors:
    def test_error_event_with_message(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[
            {"type": "session.updated"},
            {"type": "error", "error": {"message": "boom"}}])
        install_ws(fake)

        with pytest.raises(RuntimeError, match="OpenAI: boom"):
            i_openai.translate(wav_in, wav_out)

    def test_error_event_without_message_falls_back_to_dict(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[
            {"type": "session.updated"},
            {"type": "error", "error": {"code": "server_error"}}])
        install_ws(fake)

        with pytest.raises(RuntimeError, match="server_error"):
            i_openai.translate(wav_in, wav_out)

    def test_rate_limit_error_event(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[
            {"type": "error", "error": {"code": "rate_limit_exceeded",
                                        "message": "Rate limit reached for requests"}}])
        install_ws(fake)

        with pytest.raises(RuntimeError, match="Rate limit reached"):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed
        assert not wav_out.exists()

    def test_rate_limit_on_handshake_http_429(self, install_ws, wav_in, wav_out):
        exc = websocket.WebSocketBadStatusException("Handshake status 429 Too Many Requests", 429)
        install_ws(raises=exc)

        with pytest.raises(websocket.WebSocketBadStatusException) as info:
            i_openai.translate(wav_in, wav_out)
        assert info.value.status_code == 429

    def test_error_event_during_streaming_after_close_request(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_close=[{"type": "error", "error": {"message": "late failure"}}])
        install_ws(fake)

        with pytest.raises(RuntimeError, match="late failure"):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed

    def test_empty_message_means_connection_ended(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[{"type": "session.updated"}, ""])
        install_ws(fake)

        with pytest.raises(RuntimeError, match="Connection ended before session.closed"):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed

    def test_connection_dropped_during_receive(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[
            {"type": "session.updated"},
            websocket.WebSocketConnectionClosedException("Connection to remote host was lost.")])
        install_ws(fake)

        with pytest.raises(websocket.WebSocketConnectionClosedException):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed
        assert not wav_out.exists()

    def test_connection_dropped_before_session_created(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket()
        fake.q = queue.Queue()  # session.created entfernen
        fake.q.put(websocket.WebSocketConnectionClosedException("lost"))
        install_ws(fake)

        with pytest.raises(websocket.WebSocketConnectionClosedException):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed

    def test_timeout_while_waiting_for_events(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[
            {"type": "session.updated"},
            websocket.WebSocketTimeoutException("timed out")])
        install_ws(fake)

        with pytest.raises(websocket.WebSocketTimeoutException):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed

    def test_timeout_on_connect(self, install_ws, wav_in, wav_out):
        install_ws(raises=websocket.WebSocketTimeoutException("connect timed out"))
        with pytest.raises(websocket.WebSocketTimeoutException):
            i_openai.translate(wav_in, wav_out)

    def test_server_never_sends_session_closed_times_out(self, install_ws, wav_in, wav_out):
        """Server liefert Audio, aber nie session.closed -> recv läuft in den Timeout."""
        fake = FakeWebSocket(close_event=False)
        install_ws(fake)

        with pytest.raises(websocket.WebSocketTimeoutException):
            i_openai.translate(wav_in, wav_out)
        assert fake.closed

    def test_sender_failure_is_wrapped_with_cause(self, install_ws, wav_in, wav_out):
        original = BrokenPipeError("send failed")
        fake = FakeWebSocket(send_error=original)
        install_ws(fake)

        with pytest.raises(RuntimeError, match="Audio sending failed") as info:
            i_openai.translate(wav_in, wav_out)
        assert info.value.__cause__ is original
        assert fake.aborted  
        assert fake.closed
        assert not wav_out.exists()


class TestCleanup:
    def test_connection_closed_after_success(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket()
        install_ws(fake)
        i_openai.translate(wav_in, wav_out)
        assert fake.close_calls == 1
        assert fake.sent_of("session.close")  

    def test_connection_closed_after_error(self, install_ws, wav_in, wav_out):
        fake = FakeWebSocket(after_update=[{"type": "error", "error": {"message": "x"}}])
        install_ws(fake)
        with pytest.raises(RuntimeError):
            i_openai.translate(wav_in, wav_out)
        assert fake.close_calls == 1

    def test_sender_stops_after_error(self, install_ws, tmp_path, wav_out):
        long_audio = make_wav(tmp_path / "long.wav", make_pcm(TEST_CHUNK_FRAMES * 100)) 
        fake = FakeWebSocket(after_update=[
            {"type": "session.updated"},
            {"type": "error", "error": {"message": "stop now"}}])
        install_ws(fake)

        with pytest.raises(RuntimeError, match="stop now"):
            i_openai.translate(long_audio, wav_out)

        sent_before = len(fake.sent)
        import time
        time.sleep(0.1)
        assert len(fake.sent) == sent_before               
        assert len(fake.sent_of("session.input_audio_buffer.append")) < 100
        assert fake.sent_of("session.close") == []

    def test_no_connection_leak_on_validation_error(self, install_ws, tmp_path, wav_out):
        calls = install_ws(FakeWebSocket())
        bad = make_wav(tmp_path / "bad.wav", make_pcm(480), rate=16000)
        with pytest.raises(ValueError):
            i_openai.translate(bad, wav_out)
        assert calls == []


