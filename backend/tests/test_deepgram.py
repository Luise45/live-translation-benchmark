"""Deepgram STT provider tests with a simulated WebSocket; no API calls."""

import json
import queue
import time
import wave
from threading import Event

import pytest

from app.integrations import i_deepgram, i_deepl

CLOSE = i_deepgram.websocket.ABNF.OPCODE_CLOSE
TEXT = i_deepgram.websocket.ABNF.OPCODE_TEXT


def frame(message: str) -> tuple[int, bytes]:
    """A received frame like websocket-client's recv_data(); "" is a normal close."""
    if message == "":
        return CLOSE, (1000).to_bytes(2, "big")
    return TEXT, message.encode()


def test_provider_delivers_segments(monkeypatch, tmp_path):
    """The provider receives IDs, order and STT timing."""

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")

    audio_path = tmp_path / "provider_test.wav"

    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 160)

    def make_result(text, is_final, start, duration):
        return {
            "type": "Results",
            "is_final": is_final,
            "speech_final": is_final,
            "start": start,
            "duration": duration,
            "channel": {"alternatives": [{"transcript": text}]},
        }

    messages = [
        make_result("Guten", False, 0.0, 0.1),
        make_result("Guten Tag", True, 0.0, 0.2),
        make_result("Wie geht es dir?", True, 0.2, 0.3),
        {
            "type": "Metadata",
            "request_id": "test-request-123",
        },
    ]

    class FakeWebSocket:
        def __init__(self):
            self.messages = queue.Queue()
            self.sent_audio = []
            self.closed = False

        def settimeout(self, timeout):
            pass

        def send_binary(self, data):
            self.sent_audio.append(data)

        def send(self, data):
            if json.loads(data).get("type") == "CloseStream":
                for message in messages:
                    self.messages.put(json.dumps(message))
                self.messages.put("")

        def recv_data(self):
            return frame(self.messages.get(timeout=5))

        def close(self):
            self.closed = True

    connection = FakeWebSocket()

    monkeypatch.setattr(
        i_deepgram.websocket,
        "create_connection",
        lambda *args, **kwargs: connection,
    )

    def unexpected_translation(*args, **kwargs):
        raise AssertionError("The STT provider must not call translation.")

    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        unexpected_translation,
    )

    segments = []
    started_at = time.perf_counter()

    provider = i_deepgram.DeepgramSTTProvider()
    provider.stream(
        str(audio_path),
        on_segment=segments.append,
        started_at=started_at,
        source_language="de",
        cancel_event=Event(),
    )

    elapsed = time.perf_counter() - started_at

    assert [segment.text for segment in segments] == [
        "Guten",
        "Guten Tag",
        "Wie geht es dir?",
    ]
    assert [segment.is_final for segment in segments] == [
        False,
        True,
        True,
    ]

    final_segments = [segment for segment in segments if segment.is_final]

    assert [segment.segment_id for segment in final_segments] == [1, 2]
    assert [segment.start_seconds for segment in final_segments] == [
        0.0,
        0.2,
    ]
    assert [segment.duration_seconds for segment in final_segments] == [
        0.2,
        0.3,
    ]
    assert all(segment.speech_final for segment in final_segments)

    received_times = [segment.received_at_seconds for segment in segments]
    assert received_times == sorted(received_times)
    assert all(0 <= value <= elapsed for value in received_times)

    assert b"".join(connection.sent_audio) == b"\x00\x00" * 160
    assert connection.closed

    metadata = provider.metadata

    assert metadata is not None
    assert metadata.original_channels == 1
    assert metadata.sample_rate == 16000
    assert metadata.audio_duration_seconds == pytest.approx(0.01)
    assert metadata.chunks_sent == 1
    assert metadata.request_id == "test-request-123"

    assert metadata.audio_finished_at_seconds is not None
    assert 0 <= metadata.audio_finished_at_seconds <= elapsed


def test_provider_resets_stale_metadata(monkeypatch):
    """A failed restart also clears metadata from the previous session."""

    provider = i_deepgram.DeepgramSTTProvider()
    provider.metadata = i_deepgram.DeepgramStreamMetadata(
        original_channels=1,
        sample_rate=16000,
        audio_duration_seconds=1.0,
        chunks_sent=10,
        request_id="previous-request",
    )

    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="DEEPGRAM_API_KEY"):
        provider.stream(
            "unused.wav",
            on_segment=lambda segment: None,
            started_at=time.perf_counter(),
            source_language="de",
            cancel_event=Event(),
        )

    assert provider.metadata is None


@pytest.mark.parametrize(("source", "smart_format"), [("de", True), ("en-us", False)])
def test_provider_sends_language_and_smart_format(
    monkeypatch, tmp_path, source, smart_format
):
    from urllib.parse import parse_qs, urlparse

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    audio_path = tmp_path / "input.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 160)

    class FakeWebSocket:
        def __init__(self):
            self.messages = queue.Queue()

        def settimeout(self, timeout):
            pass

        def send_binary(self, data):
            pass

        def send(self, data):
            if json.loads(data).get("type") == "CloseStream":
                self.messages.put("")

        def recv_data(self):
            return frame(self.messages.get(timeout=5))

        def close(self):
            pass

    urls = []

    def connect(url, **kwargs):
        urls.append(url)
        return FakeWebSocket()

    monkeypatch.setattr(i_deepgram.websocket, "create_connection", connect)
    i_deepgram.DeepgramSTTProvider(smart_format=smart_format).stream(
        str(audio_path),
        on_segment=lambda segment: None,
        started_at=time.perf_counter(),
        source_language=source,
        cancel_event=Event(),
    )
    parameters = parse_qs(urlparse(urls[0]).query)
    assert parameters["language"] == [source]
    assert parameters["smart_format"] == [str(smart_format).lower()]
    assert parameters["endpointing"] == ["300"]


def test_provider_sends_configured_endpointing(monkeypatch, tmp_path):
    from urllib.parse import parse_qs, urlparse

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    audio_path = tmp_path / "input.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 160)
    urls = []

    def connect(url, **kwargs):
        urls.append(url)
        raise ConnectionError("no connection in tests")

    monkeypatch.setattr(i_deepgram.websocket, "create_connection", connect)
    with pytest.raises(ConnectionError):
        i_deepgram.DeepgramSTTProvider(endpointing_ms=500).stream(
            str(audio_path),
            on_segment=lambda segment: None,
            started_at=time.perf_counter(),
            source_language="de",
            cancel_event=Event(),
        )
    assert parse_qs(urlparse(urls[0]).query)["endpointing"] == ["500"]


@pytest.mark.parametrize("value", [0, -300, 300.5, True])
def test_invalid_endpointing_is_rejected(value):
    with pytest.raises(ValueError, match="Endpointing"):
        i_deepgram.DeepgramSTTProvider(endpointing_ms=value)


@pytest.mark.parametrize("language", ["", "Russian", "../de"])
def test_invalid_source_language_rejected_before_connection(language):
    with pytest.raises(ValueError, match="language code"):
        i_deepgram.DeepgramSTTProvider().stream(
            "unused.wav",
            lambda segment: None,
            started_at=0,
            source_language=language,
            cancel_event=Event(),
        )


@pytest.mark.parametrize("failure_stage", ["translation", "tts"])
def test_worker_failure_cancels_audio_upload(monkeypatch, tmp_path, failure_stage):
    from app.benchmark.cascade_pipeline import run_cascade

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-placeholder")
    path = tmp_path / "long.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 160000)

    class Socket:
        def __init__(self):
            self.messages = queue.Queue()
            self.chunks = 0
            self.closed = False

        def settimeout(self, timeout):
            pass

        def send_binary(self, data):
            self.chunks += 1
            if self.chunks == 1:
                self.messages.put(
                    json.dumps(
                        {
                            "type": "Results",
                            "is_final": True,
                            "channel": {"alternatives": [{"transcript": "Hello"}]},
                        }
                    )
                )

        def recv_data(self):
            try:
                return frame(self.messages.get(timeout=0.01))
            except queue.Empty:
                raise i_deepgram.websocket.WebSocketTimeoutException()

        def send(self, data):
            self.messages.put("")

        def close(self):
            self.closed = True

    socket = Socket()
    monkeypatch.setattr(
        i_deepgram.websocket, "create_connection", lambda *a, **k: socket
    )
    failure = RuntimeError("simulated failure")

    class Translator:
        name = "translator"

        def translate(self, text, *, source_language, target_language):
            if failure_stage == "translation":
                raise failure
            return "translated"

    class TTS:
        name = "tts"
        audio_format = "wav"

        def synthesize_stream(self, text, *, on_chunk):
            raise failure

    provider = i_deepgram.DeepgramSTTProvider()
    with pytest.raises(RuntimeError) as caught:
        run_cascade(
            path,
            stt_provider=provider,
            translation_provider=Translator(),
            source_language="en",
            target_language="DE",
            tts_provider=TTS(),
            on_audio=lambda item: None,
        )
    assert caught.value.__cause__ is failure
    assert socket.closed
    assert 0 < socket.chunks < 100
    assert provider.metadata.audio_finished_at_seconds is None


def test_vectorized_stereo_conversion_preserves_pcm16_and_avoids_overflow():
    import struct

    data = struct.pack("<8h", 32767, 32767, -32768, -32768, -3, 0, 100, -100)
    result = i_deepgram.to_mono(data, 2)
    assert struct.unpack("<4h", result) == (32767, -32768, -2, 0)
    with pytest.raises(ValueError):
        i_deepgram.to_mono(b"abc", 2)


def write_wav(path):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 160)


def stream_once(path):
    i_deepgram.DeepgramSTTProvider().stream(
        str(path),
        on_segment=lambda segment: None,
        started_at=time.perf_counter(),
        source_language="de",
        cancel_event=Event(),
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            b'{"err_code": "INVALID_AUTH", "err_msg": "request detail"}',
            "HTTP 401, INVALID_AUTH",
        ),
        (b"not json", "HTTP 401"),
        (b'{"err_code": "invalid code with spaces"}', "HTTP 401"),
    ],
)
def test_rejected_connection_reports_status_and_error_code_only(
    monkeypatch, tmp_path, body, expected
):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    path = tmp_path / "input.wav"
    write_wav(path)

    def reject(url, **kwargs):
        raise i_deepgram.websocket.WebSocketBadStatusException(
            "Handshake status 401", 401, resp_body=body
        )

    monkeypatch.setattr(i_deepgram.websocket, "create_connection", reject)
    with pytest.raises(RuntimeError) as error:
        stream_once(path)
    assert str(error.value) == f"Deepgram rejected the connection ({expected})."
    assert "request detail" not in str(error.value)
    assert error.value.__cause__ is None


class ClosingSocket:
    """Accepts audio and answers CloseStream with the given frames."""

    def __init__(self, frames):
        self.frames = queue.Queue()
        self.reply = frames

    def settimeout(self, timeout):
        pass

    def send_binary(self, data):
        pass

    def send(self, data):
        for item in self.reply:
            self.frames.put(item)

    def recv_data(self):
        return self.frames.get(timeout=5)

    def close(self):
        pass


def test_abnormal_close_reports_close_code_and_error_code(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    path = tmp_path / "input.wav"
    write_wav(path)
    reason = b"NET-0000: Deepgram did not provide a response message"
    socket = ClosingSocket([(CLOSE, (1011).to_bytes(2, "big") + reason)])
    monkeypatch.setattr(
        i_deepgram.websocket, "create_connection", lambda *a, **k: socket
    )
    with pytest.raises(RuntimeError) as error:
        stream_once(path)
    assert str(error.value) == "Deepgram closed the stream (WebSocket 1011, NET-0000)."


def test_error_message_keeps_only_the_error_code(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    path = tmp_path / "input.wav"
    write_wav(path)
    event = {"type": "Error", "description": "DATA-0000: could not decode audio xyz"}
    socket = ClosingSocket([(TEXT, json.dumps(event).encode())])
    monkeypatch.setattr(
        i_deepgram.websocket, "create_connection", lambda *a, **k: socket
    )
    with pytest.raises(RuntimeError) as error:
        stream_once(path)
    assert str(error.value) == "Deepgram reported an error (DATA-0000)."


def test_close_details_without_code():
    assert i_deepgram.close_details(b"") == (None, "WebSocket close without code")


@pytest.mark.parametrize(
    "frame_or_error",
    [(CLOSE, b""), i_deepgram.websocket.WebSocketConnectionClosedException()],
    ids=["close_without_code", "dropped_connection"],
)
def test_close_without_normal_code_is_an_error(monkeypatch, tmp_path, frame_or_error):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    path = tmp_path / "input.wav"
    write_wav(path)

    class DroppingSocket(ClosingSocket):
        def recv_data(self):
            item = self.frames.get(timeout=5)
            if isinstance(item, Exception):
                raise item
            return item

    socket = DroppingSocket([frame_or_error])
    monkeypatch.setattr(
        i_deepgram.websocket, "create_connection", lambda *a, **k: socket
    )
    with pytest.raises(RuntimeError, match="WebSocket close without code"):
        stream_once(path)
