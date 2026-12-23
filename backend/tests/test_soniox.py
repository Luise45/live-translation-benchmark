"""Soniox provider tests with a simulated WebSocket; no API calls."""

import base64
import json
import os
import queue
import time
import wave
from io import BytesIO
from threading import Event

import pytest

from app.integrations import i_soniox


def write_wav(path, frames=3200, rate=16000):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"\x00\x00" * frames)


class FakeWebSocket:
    """Replays the given messages after the client signals the end of audio."""

    def __init__(self, messages):
        self.messages = queue.Queue()
        self.replay = messages
        self.sent_text = []
        self.sent_audio = []
        self.closed = False

    def settimeout(self, timeout):
        pass

    def send(self, data):
        self.sent_text.append(data)
        if data == "":
            for message in self.replay:
                self.messages.put(json.dumps(message))
            self.messages.put("")

    def send_binary(self, data):
        self.sent_audio.append(data)

    def recv(self):
        return self.messages.get(timeout=5)

    def close(self):
        self.closed = True


def connect_with(monkeypatch, socket, calls=None):
    def connect(url, **kwargs):
        if calls is not None:
            calls.append((url, kwargs))
        return socket

    monkeypatch.setattr(i_soniox.websocket, "create_connection", connect)


def test_provider_delivers_one_translated_segment_per_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    audio_path = tmp_path / "input.wav"
    write_wav(audio_path)
    socket = FakeWebSocket(
        [
            {
                "tokens": [
                    {"text": "Hal", "is_final": False, "translation_status": "original"}
                ]
            },
            {
                "tokens": [
                    {
                        "text": "Hallo",
                        "start_ms": 0,
                        "end_ms": 400,
                        "is_final": True,
                        "translation_status": "original",
                    },
                    {
                        "text": " Welt",
                        "start_ms": 400,
                        "end_ms": 800,
                        "is_final": True,
                        "translation_status": "original",
                    },
                    {
                        "text": "Hello",
                        "is_final": True,
                        "translation_status": "translation",
                    },
                    {
                        "text": " world",
                        "is_final": True,
                        "translation_status": "translation",
                    },
                    {"text": "<end>", "is_final": True},
                ]
            },
            {
                "tokens": [
                    {
                        "text": "Wie",
                        "start_ms": 1000,
                        "end_ms": 1300,
                        "is_final": True,
                        "translation_status": "original",
                    },
                    {
                        "text": "How",
                        "is_final": True,
                        "translation_status": "translation",
                    },
                ],
                "finished": True,
            },
        ]
    )
    calls = []
    connect_with(monkeypatch, socket, calls)
    segments = []

    provider = i_soniox.SonioxTranslatingSTTProvider(target_language="en-US")
    provider.stream(
        audio_path,
        segments.append,
        started_at=time.perf_counter(),
        source_language="de",
        cancel_event=Event(),
    )

    assert [(s.segment_id, s.text) for s in segments] == [
        (1, "Hello world"),
        (2, "How"),
    ]
    assert all(s.is_final for s in segments)
    assert segments[0].start_seconds == 0.0
    assert segments[0].duration_seconds == pytest.approx(0.8)
    assert segments[1].start_seconds == pytest.approx(1.0)
    assert provider.metadata.original_texts == {1: "Hallo Welt", 2: "Wie"}
    assert calls[0][1]["header"] == ["Authorization: Bearer test-key"]
    config = json.loads(socket.sent_text[0])
    assert config["translation"] == {"type": "one_way", "target_language": "en"}
    assert config["language_hints"] == ["de"]
    assert config["enable_endpoint_detection"] is True
    assert config["audio_format"] == "pcm_s16le" and config["sample_rate"] == 16000
    assert "test-key" not in socket.sent_text[0]
    assert "context" not in config
    assert socket.sent_text[-1] == ""
    assert b"".join(socket.sent_audio) == b"\x00\x00" * 3200
    assert provider.metadata.audio_finished_at_seconds is not None
    assert socket.closed


def test_provider_sends_glossary_terms_as_context(monkeypatch, tmp_path):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    audio_path = tmp_path / "input.wav"
    write_wav(audio_path, frames=160)
    socket = FakeWebSocket([{"tokens": [], "finished": True}])
    connect_with(monkeypatch, socket)

    i_soniox.SonioxTranslatingSTTProvider(
        target_language="en",
        terms=["Abschlagszahlung", " ", "Mobil Flex 20"],
        translation_terms=[("Abschlagszahlung", "installment payment"), ("", "x")],
    ).stream(
        audio_path,
        lambda segment: None,
        started_at=time.perf_counter(),
        source_language="de",
        cancel_event=Event(),
    )

    config = json.loads(socket.sent_text[0])
    assert config["context"] == {
        "terms": ["Abschlagszahlung", "Mobil Flex 20"],
        "translation_terms": [
            {"source": "Abschlagszahlung", "target": "installment payment"}
        ],
    }


def test_provider_error_keeps_only_status_code_and_type(monkeypatch, tmp_path):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    audio_path = tmp_path / "input.wav"
    write_wav(audio_path, frames=160)
    socket = FakeWebSocket(
        [
            {
                "error_code": 401,
                "error_type": "unauthenticated",
                "error_message": "private detail",
            }
        ]
    )
    connect_with(monkeypatch, socket)

    with pytest.raises(RuntimeError) as caught:
        i_soniox.SonioxTranslatingSTTProvider(target_language="de").stream(
            audio_path,
            lambda segment: None,
            started_at=time.perf_counter(),
            source_language="en",
            cancel_event=Event(),
        )
    assert "HTTP 401, unauthenticated" in str(caught.value)
    assert "private" not in str(caught.value)


class ClosingWebSocket(FakeWebSocket):
    """Closes the connection at once, while audio is still being sent."""

    def recv(self):
        return ""


def test_connection_closed_during_audio_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    audio_path = tmp_path / "input.wav"
    write_wav(audio_path, frames=48000)  # 3 s of audio, sent in real time
    connect_with(monkeypatch, ClosingWebSocket([]))

    with pytest.raises(RuntimeError, match="closed during audio transmission"):
        i_soniox.SonioxTranslatingSTTProvider(target_language="de").stream(
            audio_path,
            lambda segment: None,
            started_at=time.perf_counter(),
            source_language="en",
            cancel_event=Event(),
        )


def test_connection_closed_before_finished_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    audio_path = tmp_path / "input.wav"
    write_wav(audio_path, frames=160)
    # tokens arrive, but the connection closes without "finished": true
    socket = FakeWebSocket(
        [
            {
                "tokens": [
                    {
                        "text": "Hallo",
                        "is_final": True,
                        "translation_status": "original",
                    },
                    {
                        "text": "Hello",
                        "is_final": True,
                        "translation_status": "translation",
                    },
                ]
            }
        ]
    )
    connect_with(monkeypatch, socket)
    segments = []

    with pytest.raises(RuntimeError, match="before the session finished"):
        i_soniox.SonioxTranslatingSTTProvider(target_language="en").stream(
            audio_path,
            segments.append,
            started_at=time.perf_counter(),
            source_language="de",
            cancel_event=Event(),
        )
    assert segments == []
    assert socket.closed


def test_provider_requires_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("SONIOX_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="SONIOX_API_KEY"):
        i_soniox.SonioxTranslatingSTTProvider(target_language="de").stream(
            tmp_path / "unused.wav",
            lambda segment: None,
            started_at=0,
            source_language="en",
            cancel_event=Event(),
        )


def test_invalid_endpoint_delay_is_rejected():
    with pytest.raises(ValueError, match="max_endpoint_delay_ms"):
        i_soniox.SonioxTranslatingSTTProvider(
            target_language="de", max_endpoint_delay_ms=100
        )


class FakeTTSWebSocket:
    """Answers each text message with the given audio blocks and a terminated message."""

    def __init__(self, blocks, error=None):
        self.blocks = blocks
        self.error = error
        self.messages = queue.Queue()
        self.sent = []
        self.closed = False

    def send(self, data):
        message = json.loads(data)
        self.sent.append(message)
        if message.get("text_end"):
            stream_id = message["stream_id"]
            if self.error:
                self.messages.put(json.dumps({"stream_id": stream_id, **self.error}))
            for block in self.blocks:
                self.messages.put(
                    json.dumps(
                        {
                            "stream_id": stream_id,
                            "audio_end": False,
                            "audio": base64.b64encode(block).decode(),
                        }
                    )
                )
            self.messages.put(json.dumps({"stream_id": stream_id, "terminated": True}))

    def recv(self):
        return self.messages.get(timeout=5)

    def close(self):
        self.closed = True


def test_tts_streams_pcm_chunks_and_returns_wav(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    monkeypatch.setenv("SONIOX_TTS_VOICE_DE", "Daniel")
    socket = FakeTTSWebSocket([b"\x01\x00\x02", b"\x00\x03\x00"])
    calls = []
    connect_with(monkeypatch, socket, calls)
    chunks = []

    provider = i_soniox.SonioxTTSProvider(target_language="de-DE", speed=0.9)
    audio = provider.synthesize_stream("Hallo", on_chunk=chunks.append)
    provider.synthesize("Welt")
    provider.close()

    assert chunks == [b"\x01\x00", b"\x02\x00\x03\x00"]
    with wave.open(BytesIO(audio), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (
            1,
            2,
            24000,
        )
        assert wav.readframes(wav.getnframes()) == b"\x01\x00\x02\x00\x03\x00"
    config, text = socket.sent[0], socket.sent[1]
    assert (
        config["model"] == "tts-rt-v2"
        and config["language"] == "de"
        and config["voice"] == "Daniel"
    )
    assert config["audio_format"] == "pcm_s16le" and config["sample_rate"] == 24000
    assert config["speed"] == 0.9
    assert text == {"text": "Hallo", "text_end": True, "stream_id": config["stream_id"]}
    assert socket.sent[2]["stream_id"] != config["stream_id"]
    assert len(calls) == 1
    assert calls[0][1]["header"] == ["Authorization: Bearer test-key"]
    assert socket.closed


def test_tts_warm_up_opens_the_connection_once(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    socket = FakeTTSWebSocket([b"\x01\x00"])
    calls = []
    connect_with(monkeypatch, socket, calls)

    provider = i_soniox.SonioxTTSProvider(target_language="en")
    provider.warm_up()
    assert len(calls) == 1 and socket.sent == []
    provider.synthesize("Hello")
    assert len(calls) == 1


def test_tts_keepalive_only_while_no_stream_is_active(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    monkeypatch.setattr(i_soniox, "TTS_KEEPALIVE_SECONDS", 0.01)
    socket = FakeTTSWebSocket([b"\x01\x00"])
    connect_with(monkeypatch, socket)

    provider = i_soniox.SonioxTTSProvider(target_language="en")
    provider.warm_up()
    time.sleep(0.1)
    provider.synthesize("Hello")
    provider.close()
    sent_after_close = len(socket.sent)
    time.sleep(0.05)

    keepalives = [m for m in socket.sent if m == {"keep_alive": True}]
    assert keepalives
    config_index = next(i for i, m in enumerate(socket.sent) if "model" in m)
    # Config and text of the stream are sent directly after each other.
    assert socket.sent[config_index + 1]["text"] == "Hello"
    assert len(socket.sent) == sent_after_close
    assert socket.closed


def test_tts_error_keeps_only_status_code_and_type(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "test-key")
    socket = FakeTTSWebSocket(
        [],
        error={
            "error_code": 400,
            "error_type": "invalid_request",
            "error_message": "private detail",
        },
    )
    connect_with(monkeypatch, socket)
    with pytest.raises(RuntimeError) as caught:
        i_soniox.SonioxTTSProvider(target_language="en").synthesize("Hello")
    assert "HTTP 400, invalid_request" in str(caught.value)
    assert "private" not in str(caught.value)


def test_tts_requires_api_key_and_valid_speed(monkeypatch):
    monkeypatch.delenv("SONIOX_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="SONIOX_API_KEY"):
        i_soniox.SonioxTTSProvider(target_language="en")
    with pytest.raises(ValueError, match="speed"):
        i_soniox.SonioxTTSProvider(target_language="en", speed=2.0)


def test_tts_voice_per_target_language(monkeypatch):
    for name in [n for n in os.environ if n.startswith("SONIOX_TTS_VOICE")]:
        monkeypatch.delenv(name)
    assert i_soniox.voice_for("de") == i_soniox.DEFAULT_VOICE
    monkeypatch.setenv("SONIOX_TTS_VOICE", "Maya")
    monkeypatch.setenv("SONIOX_TTS_VOICE_EN", "Adrian")
    assert i_soniox.voice_for("en-US") == "Adrian"
    assert i_soniox.voice_for("de") == "Maya"
