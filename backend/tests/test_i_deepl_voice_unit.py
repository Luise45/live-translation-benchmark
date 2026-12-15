"""
Unit tests for integrations/i_deepl_voice.py.

No internet and no API key needed: the REST call and the WebSocket are fakes.
The fake server sends the messages from DeepL's WebSocket protocol.

Run (in folder backend/):
    python -m pytest tests/test_i_deepl_voice_unit.py -v
"""

import base64
import importlib
import io
import json
import queue
import sys
import threading
import types
import urllib.error
import wave

import numpy as np
import pytest


class FakeTimeout(Exception):
    pass


class FakeClosed(Exception):
    pass


@pytest.fixture
def voice(monkeypatch):
    """Imports i_deepl_voice with a fake websocket module."""
    fake = types.ModuleType("websocket")
    fake.WebSocketTimeoutException = FakeTimeout
    fake.WebSocketConnectionClosedException = FakeClosed
    fake.create_connection = None  # set by the tests that need it
    monkeypatch.setitem(
        sys.modules, "websocket", fake
    )  # if websocket-client is missing
    module = importlib.import_module("app.integrations.i_deepl_voice")
    monkeypatch.setattr(module, "websocket", fake)
    return module


def test_chunk_is_100_ms(voice):
    assert voice.CHUNK_FRAMES == 1600  # 16000 samples/s * 0.1 s
    assert voice.SOURCE_CONTENT_TYPE == "audio/pcm;encoding=s16le;rate=16000"
    assert voice.TARGET_CONTENT_TYPE == "audio/pcm;encoding=s16le;rate=24000"


def test_elapsed_ms(voice):
    assert voice.elapsed_ms(2.5, 1.0) == 1500.0
    assert voice.elapsed_ms(None, 1.0) is None
    assert voice.elapsed_ms(2.0, None) is None


def write_wav(path, rate=16000, channels=1, seconds=0.5, freq=440):
    """Writes a small sine-tone WAV for tests."""
    t = np.arange(int(rate * seconds)) / rate
    frames = np.repeat(0.5 * np.sin(2 * np.pi * freq * t), channels)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((frames * 32767).astype("<i2").tobytes())
    return path


def test_check_input_audio_ok(voice, tmp_path):
    path = write_wav(tmp_path / "in.wav", seconds=0.5)
    assert voice.check_input_audio(path) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "rate, channels, seconds",
    [
        (24000, 1, 0.5),  # wrong sample rate
        (16000, 2, 0.5),  # stereo
        (16000, 1, 0.0),  # empty
    ],
)
def test_check_input_audio_wrong(voice, tmp_path, rate, channels, seconds):
    path = write_wav(tmp_path / "in.wav", rate, channels, seconds)
    with pytest.raises(ValueError):
        voice.check_input_audio(path)


def test_get_api_key_prefers_voice_key(voice, monkeypatch):
    monkeypatch.setenv("DEEPL_VOICE_API_KEY", "  pro-voice-key  ")
    monkeypatch.setenv("DEEPL_API_KEY", "other-key")
    assert voice.get_api_key() == "pro-voice-key"


def test_get_api_key_falls_back(voice, monkeypatch):
    monkeypatch.delenv("DEEPL_VOICE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPL_API_KEY", "pro-key")
    assert voice.get_api_key() == "pro-key"


def test_get_api_key_missing(voice, monkeypatch):
    monkeypatch.delenv("DEEPL_VOICE_API_KEY", raising=False)
    monkeypatch.delenv("DEEPL_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPL_VOICE_API_KEY"):
        voice.get_api_key()


def test_get_api_key_free_key_is_rejected(voice, monkeypatch):
    monkeypatch.delenv("DEEPL_VOICE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPL_API_KEY", "abc-123:fx")
    with pytest.raises(ValueError, match="Free key"):
        voice.get_api_key()


@pytest.mark.parametrize("source, target", [("de", "en"), ("en", "de")])
def test_build_session_request(voice, source, target):
    body = voice.build_session_request(source, target)
    assert body["source_media_content_type"] == "audio/pcm;encoding=s16le;rate=16000"
    assert body["target_media_content_type"] == "audio/pcm;encoding=s16le;rate=24000"
    assert body["source_language"] == source
    assert body["source_language_mode"] == "auto"
    assert body["target_languages"] == [target]
    assert body["target_media_languages"] == [target]
    assert body["message_format"] == "json"


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def fake_session_ok(calls):
    def urlopen(request, timeout):
        calls.append(
            {
                "url": request.full_url,
                "headers": dict(request.header_items()),
                "body": json.loads(request.data),
                "timeout": timeout,
            }
        )
        return FakeResponse(
            json.dumps(
                {
                    "streaming_url": "wss://api.deepl.com/v3/voice/realtime/connect",
                    "token": "one/time+token",
                    "session_id": "abc",
                }
            ).encode()
        )

    return urlopen


def test_request_session_ok(voice, monkeypatch):
    calls = []
    monkeypatch.setattr(voice.urllib.request, "urlopen", fake_session_ok(calls))
    url, token = voice.request_session("pro-key", {"a": 1})
    assert url == "wss://api.deepl.com/v3/voice/realtime/connect"
    assert token == "one/time+token"
    call = calls[0]
    assert call["url"] == voice.SESSION_URL
    assert call["headers"]["Authorization"] == "DeepL-Auth-Key pro-key"
    assert call["body"] == {"a": 1}
    assert call["timeout"] == voice.SESSION_TIMEOUT_S


def test_request_session_http_error(voice, monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            403,
            "Forbidden",
            {},
            io.BytesIO(b'{"message": "Voice API not enabled"}'),
        )

    monkeypatch.setattr(voice.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="HTTP 403.*Voice API not enabled"):
        voice.request_session("pro-key", {})


def test_connect_adds_token(voice):
    calls = []
    voice.websocket.create_connection = lambda url, **kw: calls.append(url) or "ws"
    assert voice.connect("wss://host/connect", "one/time+token") == "ws"
    assert calls == ["wss://host/connect?token=one%2Ftime%2Btoken"]


class ScriptedWebSocket:
    """Returns prepared messages one by one; an Exception class is raised."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.sent = []

    def recv(self):
        message = self.messages.pop(0)
        if isinstance(message, type) and issubclass(message, Exception):
            raise message()
        return message

    def send(self, message):
        self.sent.append(json.loads(message))


def test_receive_text_and_bytes(voice):
    ws = ScriptedWebSocket(['{"a": 1}', b'{"b": 2}'])
    assert voice.receive(ws) == {"a": 1}
    assert voice.receive(ws) == {"b": 2}


def test_receive_timeout_returns_none(voice):
    assert voice.receive(ScriptedWebSocket([FakeTimeout])) is None


def test_receive_deepl_error(voice):
    error = {
        "error": {
            "request_type": "x",
            "error_code": 400,
            "reason_code": 1,
            "error_message": "Audio format not supported",
        }
    }
    with pytest.raises(RuntimeError, match="Audio format not supported"):
        voice.receive(ScriptedWebSocket([json.dumps(error)]))


def test_receive_closed_connection(voice):
    with pytest.raises(ConnectionError):
        voice.receive(ScriptedWebSocket([""]))


def test_audio_message(voice):
    message = voice.audio_message(b"\x01\x02\x03\x04")
    assert (
        base64.b64decode(message["source_media_chunk"]["data"]) == b"\x01\x02\x03\x04"
    )


def test_send_audio_streams_chunks(voice, tmp_path):
    ws = ScriptedWebSocket([])
    timing, errors = {}, []
    path = write_wav(tmp_path / "in.wav", seconds=0.3)

    voice.send_audio(ws, path, timing, threading.Event(), errors)

    chunks = [
        m["source_media_chunk"]["data"] for m in ws.sent if "source_media_chunk" in m
    ]
    assert len(chunks) == 3
    assert all(len(base64.b64decode(c)) == 3200 for c in chunks)
    assert ws.sent[-1] == {"end_of_source_media": {}}
    assert timing["input_end"] >= timing["input_start"]
    assert errors == []


def loud_pcm(samples, value=2000):
    return value.to_bytes(2, "little", signed=True) * samples


def test_has_speech(voice):
    assert voice.has_speech(b"\x00\x00" * 100) is False
    assert (
        voice.has_speech(b"\x00\x00" * 99 + (3000).to_bytes(2, "little", signed=True))
        is True
    )


def media_event(*packets):
    return {
        "target_media_chunk": {
            "language": "en",
            "duration": 100,
            "data": [base64.b64encode(p).decode() for p in packets],
        }
    }


def test_handle_event_collects_audio_and_speech_times(voice):
    timing, collected = {}, voice.new_collected()
    voice.handle_event(media_event(b"\x00\x00" * 10), 1.0, timing, collected)  # silence
    voice.handle_event(media_event(loud_pcm(10), loud_pcm(10)), 2.0, timing, collected)
    voice.handle_event(media_event(b"\x00\x00" * 10), 3.0, timing, collected)  # silence

    assert len(collected["audio"]) == 4
    assert timing["first_output_audio"] == 1.0
    assert timing["first_speech_audio"] == 2.0  # silence does not count
    assert timing["last_speech_audio"] == 2.0
    assert timing["last_output_audio"] == 3.0


def test_handle_event_collects_transcripts(voice):
    timing, collected = {}, voice.new_collected()
    second = {"text": "wie geht's?", "start_time": 900, "end_time": 1500}
    first = {"text": "Hallo,", "start_time": 0, "end_time": 800}
    voice.handle_event(
        {
            "source_transcript_update": {
                "concluded": [second],
                "tentative": [{"text": "x", "start_time": 2000}],
            }
        },
        1.0,
        timing,
        collected,
    )
    voice.handle_event(
        {"source_transcript_update": {"concluded": [first, second], "tentative": []}},
        1.1,
        timing,
        collected,
    )
    voice.handle_event(
        {
            "target_transcript_update": {
                "language": "en",
                "concluded": [{"text": "Hello", "start_time": 0, "end_time": 800}],
                "tentative": [],
            }
        },
        1.2,
        timing,
        collected,
    )

    assert voice.joined_text(collected["source_segments"]) == "Hallo, wie geht's?"
    assert voice.joined_text(collected["target_segments"]) == "Hello"
    assert collected["done"] is False


def test_handle_event_end_of_stream(voice):
    timing, collected = {}, voice.new_collected()
    voice.handle_event(
        {"end_of_target_media": {"language": "en"}}, 1.0, timing, collected
    )
    assert collected["done"] is False
    voice.handle_event({"end_of_stream": {}}, 1.1, timing, collected)
    assert collected["done"] is True


def test_is_finished(voice):
    collected = voice.new_collected()
    assert voice.is_finished({"input_end": None}, collected, 100.0) is False
    assert voice.is_finished({"input_end": 10.0}, collected, 11.0) is False
    max_wait = voice.MAX_WAIT_AFTER_INPUT_S
    assert (
        voice.is_finished({"input_end": 10.0}, collected, 10.0 + max_wait + 1) is True
    )
    collected["done"] = True
    assert voice.is_finished({"input_end": None}, collected, 0.0) is True


def test_hit_max_wait(voice):
    max_wait = voice.MAX_WAIT_AFTER_INPUT_S
    assert voice.hit_max_wait({"input_end": 0.0}, max_wait + 1) is True
    assert voice.hit_max_wait({"input_end": 0.0}, 1.0) is False
    assert voice.hit_max_wait({}, 999.0) is False


def test_write_output_wav(voice, tmp_path):
    path = tmp_path / "out.wav"
    voice.write_output_wav(path, [b"\x00\x00" * 12000, b"\x00\x00" * 12000])
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (1, 24000, 24000)


def test_build_latency(voice):
    timing = {
        "input_start": 1.0,
        "input_end": 5.0,
        "first_output_audio": 1.6,
        "first_speech_audio": 1.9,
        "last_speech_audio": 5.5,
    }
    latency = voice.build_latency(timing, 4.0)
    assert latency["first_audio_latency_ms"] == pytest.approx(900.0)  # first speech
    assert latency["first_any_audio_latency_ms"] == pytest.approx(600.0)
    assert latency["completion_lag_ms"] == pytest.approx(500.0)
    assert latency["input_duration_seconds"] == 4.0
    assert latency["timed_out"] is False
    assert voice.build_latency({"timed_out": True}, 1.0)["timed_out"] is True


class FakeDeepLServer:
    """Answers like the DeepL Voice WebSocket API (JSON messages)."""

    def __init__(self, loud=True, error=None, send_end=True):
        self.loud = loud  # True: speech-like audio, False: only silence
        self.error = error  # error message to send on the first chunk
        self.send_end = send_end  # False: never send end_of_stream
        self.sent = []
        self.q = queue.Queue()
        self.timeout = 30
        self.first_chunk = True
        self.closed = False

    def send(self, message):
        event = json.loads(message)
        self.sent.append(event)
        if "source_media_chunk" in event:
            if self.error:
                self.q.put(
                    json.dumps(
                        {
                            "error": {
                                "request_type": "source_media_chunk",
                                "error_code": 400,
                                "reason_code": 4000,
                                "error_message": self.error,
                            }
                        }
                    )
                )
                return
            if self.first_chunk:
                self.first_chunk = False
                self.q.put(
                    json.dumps(
                        {
                            "source_transcript_update": {
                                "concluded": [
                                    {
                                        "text": "Guten Tag",
                                        "start_time": 0,
                                        "end_time": 500,
                                        "language": "de",
                                    }
                                ],
                                "tentative": [],
                            }
                        }
                    )
                )
                self.q.put(
                    json.dumps(
                        {
                            "target_transcript_update": {
                                "language": "en",
                                "concluded": [
                                    {
                                        "text": "Good afternoon",
                                        "start_time": 0,
                                        "end_time": 500,
                                    }
                                ],
                                "tentative": [],
                            }
                        }
                    )
                )
            # "translated" audio: 24 kHz, same length as the 16 kHz input chunk
            samples = len(base64.b64decode(event["source_media_chunk"]["data"])) // 2
            sample = (
                (2000).to_bytes(2, "little", signed=True) if self.loud else b"\x00\x00"
            )
            out = sample * (samples * 3 // 2)
            self.q.put(
                json.dumps(
                    {
                        "target_media_chunk": {
                            "language": "en",
                            "duration": 100,
                            "data": [base64.b64encode(out).decode()],
                        }
                    }
                )
            )
        elif "end_of_source_media" in event and self.send_end:
            for end in (
                {"end_of_source_transcript": {}},
                {"end_of_target_transcript": {"language": "en"}},
                {"end_of_target_media": {"language": "en"}},
                {"end_of_stream": {}},
            ):
                self.q.put(json.dumps(end))

    def settimeout(self, timeout):
        self.timeout = timeout

    def recv(self):
        try:
            return self.q.get(timeout=self.timeout)
        except queue.Empty:
            raise FakeTimeout()

    def close(self):
        self.closed = True


@pytest.fixture
def fast(voice, monkeypatch):
    """Short waiting times, a fake key and a fake REST session."""
    monkeypatch.setattr(voice, "RECV_POLL_S", 0.05)
    monkeypatch.setenv("DEEPL_VOICE_API_KEY", "pro-key")
    voice.session_calls = []
    monkeypatch.setattr(
        voice.urllib.request, "urlopen", fake_session_ok(voice.session_calls)
    )
    return voice


@pytest.mark.parametrize("source, target", [("de", "en"), ("en", "de")])
def test_translate_full_session(fast, tmp_path, source, target):
    server = FakeDeepLServer()
    urls = []
    fast.websocket.create_connection = lambda url, **kw: urls.append(url) or server
    output = tmp_path / "out.wav"

    source_text, translated, latency = fast.translate(
        write_wav(tmp_path / "in.wav", seconds=0.5), output, source, target
    )

    assert source_text == "Guten Tag"
    assert translated == "Good afternoon"
    assert latency["first_audio_latency_ms"] is not None
    assert latency["timed_out"] is False
    assert fast.session_calls[0]["body"]["target_media_languages"] == [target]
    assert urls[0].endswith("?token=one%2Ftime%2Btoken")
    with wave.open(str(output)) as w:
        assert w.getframerate() == 24000
        assert w.getnframes() == 12000  # 0.5 s at 24 kHz
    assert server.sent[-1] == {"end_of_source_media": {}}
    assert server.closed


def test_translate_same_input_and_output(fast, tmp_path):
    path = write_wav(tmp_path / "in.wav")
    with pytest.raises(ValueError, match="different"):
        fast.translate(path, path, "de", "en")


def test_translate_deepl_error(fast, tmp_path):
    server = FakeDeepLServer(error="Audio format not supported")
    fast.websocket.create_connection = lambda url, **kw: server
    with pytest.raises(RuntimeError, match="Audio format not supported"):
        fast.translate(
            write_wav(tmp_path / "in.wav", seconds=0.2),
            tmp_path / "out.wav",
            "de",
            "en",
        )
    assert server.closed


def test_translate_only_silence_is_an_error(fast, tmp_path):
    server = FakeDeepLServer(loud=False)
    fast.websocket.create_connection = lambda url, **kw: server
    with pytest.raises(RuntimeError, match="only silence"):
        fast.translate(
            write_wav(tmp_path / "in.wav", seconds=0.2),
            tmp_path / "out.wav",
            "de",
            "en",
        )


def test_translate_without_end_of_stream_is_marked(fast, tmp_path, monkeypatch):
    monkeypatch.setattr(fast, "MAX_WAIT_AFTER_INPUT_S", 0.3)
    server = FakeDeepLServer(send_end=False)
    fast.websocket.create_connection = lambda url, **kw: server
    _, _, latency = fast.translate(
        write_wav(tmp_path / "in.wav", seconds=0.2), tmp_path / "out.wav", "de", "en"
    )
    assert latency["timed_out"] is True
