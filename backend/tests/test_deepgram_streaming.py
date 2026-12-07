from threading import Event
from app.benchmark import streaming_deepgram_deepl as cascade
import json
import pytest
import queue
import time
import wave

from app.integrations import i_deepgram_streaming, i_deepl

@pytest.mark.parametrize(("source", "target", "api_source", "api_target", "smart_format"), [
    ("de", "EN-US", "DE", "EN-US", True),
    ("ru", "de", "RU", "DE", False),
    ("es", "en", "ES", "EN-US", True),
    ("en-us", "de", "EN", "DE", True),
])
def test_nur_finalisierte_abschnitte_uebersetzen(
    monkeypatch, tmp_path, source, target, api_source, api_target, smart_format
):
    """Nur finale Deepgram-Ergebnisse werden mit DeepL übersetzt."""

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPL_API_KEY", "test-key")

    audio_path = tmp_path / "test.wav"

    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 3200)

    messages = [
        {
            "type": "Results",
            "is_final": False,
            "channel": {
                "alternatives": [
                    {"transcript": "Guten"}
                ]
            },
        },
        {
            "type": "Results",
            "is_final": True,
            "speech_final": False,
            "channel": {
                "alternatives": [
                    {"transcript": "Guten Tag"}
                ]
            },
        },
    ]

    class FakeWebSocket:
        def __init__(self):
            self.messages = queue.Queue()

        def settimeout(self, timeout):
            pass

        def send_binary(self, data):
            pass

        def send(self, data):
            if json.loads(data).get("type") == "CloseStream":
                for message in messages:
                    self.messages.put(json.dumps(message))
                self.messages.put("")

        def recv(self):
            return self.messages.get(timeout=5)

        def close(self):
            pass

    def connect(url, **kwargs):
        from urllib.parse import parse_qs, urlparse
        parameters = parse_qs(urlparse(url).query)
        assert parameters["language"] == [source]
        assert parameters["smart_format"] == [str(smart_format).lower()]
        return FakeWebSocket()

    monkeypatch.setattr(i_deepgram_streaming.websocket, "create_connection", connect)

    translated_texts = []

    class FakeDeepLClient:
        def __init__(self, api_key, **kwargs):
            assert api_key == "test-key"

        def close(self):
            pass

        def translate_text(self, text, *, source_lang, target_lang):
            assert source_lang == api_source
            assert target_lang == api_target

            translated_texts.append(text)

            class Result:
                text = "Hello"

            return Result()

    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        FakeDeepLClient,
    )

    output_path = tmp_path / "result.json"

    result = i_deepgram_streaming.transcribe_streaming(
        str(audio_path),
        output_path=str(output_path),
        target_lang=target,
        source_lang=source,
        smart_format=smart_format,
    )

    assert len(result["interim_results"]) == 1
    assert len(result["final_results"]) == 1
    assert translated_texts == ["Guten Tag"]
    assert result["final_results"][0]["speech_final"] is False

    assert result["transcript"] == "Guten Tag"
    assert result["provider"] == "deepgram"
    assert result["translation_provider"] == "deepl"
    assert result["target_language"] == api_target
    assert result["language"] == source
    assert result["smart_format"] is smart_format
    assert result["translated_segments"] == 1

    final_segment = result["final_results"][0]
    translation = result["translation_results"][0]

    assert final_segment["segment_id"] == 1
    assert final_segment["text"] == "Guten Tag"

    assert translation["segment_id"] == final_segment["segment_id"]
    assert translation["original_text"] == final_segment["text"]
    assert translation["translated_text"] == "Hello"
    assert translation["translation_seconds"] >= 0
    assert translation["queue_wait_seconds"] >= 0

    assert (
        final_segment["received_at_seconds"]
        <= translation["completed_at_seconds"]
        <= result["total_elapsed_seconds"]
    )

    assert result["input_audio"] == str(audio_path)
    assert result["original_channels"] == 1
    assert result["stream_channels"] == 1
    assert result["sample_rate"] == 16000
    assert result["audio_duration_seconds"] == pytest.approx(0.2)
    assert result["chunk_ms"] == 100
    assert result["chunks_sent"] == 2

    assert result["audio_finished_at_seconds"] is not None
    assert (
        0 <= result["audio_finished_at_seconds"]
        <= result["total_elapsed_seconds"]
    )

    assert output_path.is_file()

    saved_result = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert saved_result == result
    metrics = saved_result["metrics_ms"]
    assert metrics["total_processing_ms"] >= 0
    assert metrics["segments"][0]["translation_ms"] >= 0
    assert metrics["segments"][0]["queue_wait_ms"] >= 0
    assert metrics["segments"][0]["segment_id"] == translation["segment_id"]

def test_streaming_provider_liefert_segmente(monkeypatch, tmp_path):
    """Der Provider erhält IDs, Reihenfolge und STT-Zeitangaben."""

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
            "channel": {
                "alternatives": [{"transcript": text}]
            },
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

        def recv(self):
            return self.messages.get(timeout=5)

        def close(self):
            self.closed = True

    connection = FakeWebSocket()

    monkeypatch.setattr(
        i_deepgram_streaming.websocket,
        "create_connection",
        lambda *args, **kwargs: connection,
    )

    def unexpected_translation(*args, **kwargs):
        raise AssertionError(
            "Der STT-Provider darf keine Übersetzung aufrufen."
        )

    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        unexpected_translation,
    )

    segments = []
    started_at = time.perf_counter()

    provider = i_deepgram_streaming.DeepgramStreamingProvider()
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

    final_segments = [
        segment for segment in segments if segment.is_final
    ]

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

    received_times = [
        segment.received_at_seconds for segment in segments
    ]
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

def test_provider_setzt_alte_metadaten_zurueck(monkeypatch):
    """Auch ein fehlgeschlagener Neustart entfernt alte Sitzungsdaten."""

    provider = i_deepgram_streaming.DeepgramStreamingProvider()
    provider.metadata = i_deepgram_streaming.DeepgramStreamMetadata(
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

def test_streaming_speichert_audio_vor_ende_der_eingabe(
    monkeypatch, tmp_path
):
    """Audio wird während der Eingabe gespeichert und korrekt zugeordnet."""

    from pathlib import Path
    from threading import Event

    from app.integrations import i_elevenlabs

    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPL_API_KEY", "test-key")
    monkeypatch.setenv("ELEVEN_API_KEY", "test-key")
    monkeypatch.setenv("VOICE_ID", "test-voice")

    audio_path = tmp_path / "input.wav"
    output_path = tmp_path / "result.json"

    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 3200)

    first_audio_saved = Event()
    input_finished = Event()
    saved_before_input_end = []

    # Das tatsächliche Schreiben bleibt erhalten. Zusätzlich merken wir,
    # ob die Eingabe zum Speicherzeitpunkt noch läuft.
    original_write_bytes = Path.write_bytes

    def observe_write_bytes(path, data):
        written = original_write_bytes(path, data)

        if path.suffix == ".wav":
            saved_before_input_end.append(
                not input_finished.is_set()
            )
            first_audio_saved.set()

        return written

    monkeypatch.setattr(Path, "write_bytes", observe_write_bytes)

    class FakeWebSocket:
        def __init__(self):
            self.messages = queue.Queue()
            self.chunks_sent = 0

        def settimeout(self, timeout):
            pass

        def send_binary(self, data):
            self.chunks_sent += 1

            if self.chunks_sent == 1:
                for text in ("Hallo", "Welt"):
                    self.messages.put(json.dumps({
                        "type": "Results",
                        "is_final": True,
                        "channel": {
                            "alternatives": [
                                {"transcript": text}
                            ]
                        },
                    }))

            elif self.chunks_sent == 2:
                if not first_audio_saved.wait(timeout=5):
                    raise AssertionError(
                        "Keine WAV-Datei während der Audioeingabe."
                    )

        def send(self, data):
            if json.loads(data).get("type") == "CloseStream":
                input_finished.set()
                self.messages.put(json.dumps({
                    "type": "Metadata",
                    "request_id": "streaming-test",
                }))
                self.messages.put("")

        def recv(self):
            try:
                return self.messages.get(timeout=1)
            except queue.Empty:
                raise (
                    i_deepgram_streaming.websocket
                    .WebSocketTimeoutException()
                )

        def close(self):
            pass

    monkeypatch.setattr(
        i_deepgram_streaming.websocket,
        "create_connection",
        lambda *args, **kwargs: FakeWebSocket(),
    )

    class FakeDeepLClient:
        def __init__(self, api_key, **kwargs):
            assert api_key == "test-key"

        def close(self):
            pass

        def translate_text(self, text, *, source_lang, target_lang):
            assert source_lang == "DE"
            assert target_lang == "EN-US"

            class Result:
                pass

            result = Result()
            result.text = f"EN: {text}"
            return result

    monkeypatch.setattr(
        i_deepl.deepl,
        "DeepLClient",
        FakeDeepLClient,
    )

    tts_texts = []

    sessions = []

    class FakeSession:
        def __init__(self):
            self.headers = {}
            self.closed = False
            sessions.append(self)

        def post(self, url, *, params, json, headers, timeout, allow_redirects, stream=False):
            import requests
            assert params == {"output_format": "pcm_24000"}
            assert json["language_code"] == "en"
            text = json["text"]
            tts_texts.append(text)
            response = requests.Response()
            response.status_code = 200
            response._content = text.encode("utf-16-le")
            response._content_consumed = True
            return response

        def close(self):
            self.closed = True

    monkeypatch.setattr(i_elevenlabs.requests, "Session", FakeSession)

    result = i_deepgram_streaming.transcribe_streaming(
        str(audio_path),
        output_path=str(output_path),
        source_lang="DE", target_lang="EN-US",
        enable_tts=True,
    )

    assert input_finished.is_set()
    assert saved_before_input_end[0] is True
    assert tts_texts == ["EN: Hallo", "EN: Welt"]

    assert result["tts_provider"] == "elevenlabs"
    assert result["synthesized_segments"] == 2
    assert result["request_id"] == "streaming-test"

    audio_results = result["audio_results"]

    assert [item["sequence"] for item in audio_results] == [1, 2]
    assert [item["segment_id"] for item in audio_results] == [1, 2]
    assert [item["translated_text"] for item in audio_results] == [
        "EN: Hallo",
        "EN: Welt",
    ]

    for item, expected_text in zip(
        audio_results,
        ("EN: Hallo", "EN: Welt"),
        strict=True,
    ):
        saved_audio = Path(item["audio_path"])

        assert saved_audio.is_file()
        assert saved_audio.suffix == ".wav"
        with wave.open(str(saved_audio), "rb") as audio:
            assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 24000)
            assert audio.readframes(audio.getnframes()) == expected_text.encode("utf-16-le")
        assert item["audio_format"] == "wav"
        assert item["provider"] == "elevenlabs"
        assert item["queue_wait_seconds"] >= 0
        assert item["synthesis_seconds"] >= 0
        assert (
            item["completed_at_seconds"]
            <= item["available_at_seconds"]
            <= item["saved_at_seconds"]
            <= result["total_elapsed_seconds"]
        )

    assert result["time_to_first_audio_seconds"] == pytest.approx(
        audio_results[0]["available_at_seconds"] - result["audio_started_at_seconds"]
    )
    assert result["metrics_ms"]["time_to_first_audio_ms"] == pytest.approx(
        result["time_to_first_audio_seconds"] * 1000
    )
    assert result["metrics_ms"]["audio_segments"][0]["queue_wait_ms"] == pytest.approx(
        audio_results[0]["queue_wait_seconds"] * 1000
    )
    assert len(sessions) == 1 and sessions[0].closed

    saved_result = json.loads(
        output_path.read_text(encoding="utf-8")
    )
    assert saved_result == result

def test_wrapper_closes_translation_provider_on_failure(monkeypatch, tmp_path):
    from types import SimpleNamespace

    audio = tmp_path / "input.wav"
    audio.write_bytes(b"unused by simulated cascade")
    closed = []
    provider = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(cascade, "DeepLTranslationProvider", lambda: provider)

    def fail(*args, **kwargs):
        assert kwargs["translation_provider"] is provider
        raise RuntimeError("simulated cascade failure")

    monkeypatch.setattr(cascade, "run_streaming_cascade", fail)
    with pytest.raises(RuntimeError, match="simulated cascade failure"):
        i_deepgram_streaming.transcribe_streaming(str(audio), source_lang="de", target_lang="en")
    assert closed == [True]


@pytest.mark.parametrize("language", ["", "Russian", "../de"])
def test_invalid_source_language_rejected_before_connection(language):
    with pytest.raises(ValueError, match="language code"):
        i_deepgram_streaming.DeepgramStreamingProvider().stream(
            "unused.wav", lambda segment: None, started_at=0,
            source_language=language, cancel_event=Event(),
        )


@pytest.mark.parametrize("entrypoint", [cascade, i_deepgram_streaming])
@pytest.mark.parametrize("enable_tts", [False, True])
def test_cli_forwards_language_and_format_options(monkeypatch, entrypoint, enable_tts):
    import sys

    calls = []
    monkeypatch.setattr(cascade, "transcribe_streaming", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(sys, "argv", [
        "streaming", "input.wav", "--source-lang", "ru", "--target-lang", "de",
        "--no-smart-format",
    ] + (["--tts"] if enable_tts else []))
    entrypoint.main()
    assert calls[0][1] == {"target_lang": "de", "source_lang": "ru", "smart_format": False, "enable_tts": enable_tts, "warm_up": False, "tts_timeout_seconds": 10.0}


@pytest.mark.parametrize("failure_stage", ["translation", "tts"])
def test_worker_failure_cancels_audio_upload(monkeypatch, tmp_path, failure_stage):
    from app.benchmark.streaming_cascade import run_streaming_cascade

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
                self.messages.put(json.dumps({
                    "type": "Results", "is_final": True,
                    "channel": {"alternatives": [{"transcript": "Hello"}]},
                }))

        def recv(self):
            try:
                return self.messages.get(timeout=.01)
            except queue.Empty:
                raise i_deepgram_streaming.websocket.WebSocketTimeoutException()

        def send(self, data):
            self.messages.put("")

        def close(self):
            self.closed = True

    socket = Socket()
    monkeypatch.setattr(i_deepgram_streaming.websocket, "create_connection", lambda *a, **k: socket)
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

        def synthesize(self, text):
            raise failure

    provider = i_deepgram_streaming.DeepgramStreamingProvider()
    with pytest.raises(RuntimeError) as caught:
        run_streaming_cascade(
            path, stt_provider=provider, translation_provider=Translator(),
            source_language="en", target_language="DE",
            tts_provider=TTS(), on_audio=lambda item: None,
        )
    assert caught.value.__cause__ is failure
    assert socket.closed
    assert 0 < socket.chunks < 100
    assert provider.metadata.audio_finished_at_seconds is None


@pytest.mark.parametrize("warm_up", [False, True])
def test_measurement_excludes_setup_and_warm_up_but_total_includes_them(monkeypatch, tmp_path, warm_up):
    from app.core.models import STTSegment, TranslatedSegment, SynthesizedSegment
    from types import SimpleNamespace

    now = [100.0]
    calls = []
    monkeypatch.setattr(cascade.time, "perf_counter", lambda: now[0])
    path = tmp_path / "input.wav"
    path.write_bytes(b"not read by the fake STT")
    metadata = i_deepgram_streaming.DeepgramStreamMetadata(
        original_channels=1, sample_rate=24000, audio_duration_seconds=10,
        audio_started_at_seconds=4.0, audio_finished_at_seconds=14.0,
    )
    monkeypatch.setattr(cascade, "DeepgramStreamingProvider", lambda **k:
                        SimpleNamespace(name="stt", metadata=metadata))

    def warm():
        calls.append("warm_up")
        now[0] += 5

    def translator():
        now[0] += 2
        return SimpleNamespace(name="translation", warm_up=warm,
                               close=lambda: calls.append("translation_closed"))

    monkeypatch.setattr(cascade, "DeepLTranslationProvider", translator)
    monkeypatch.setattr(cascade, "ElevenLabsTTSProvider", lambda **k:
                        SimpleNamespace(name="tts", close=lambda: calls.append("tts_closed")))

    def run(*args, **kwargs):
        assert kwargs["started_at"] == (107.0 if warm_up else 102.0)
        origin = kwargs["started_at"]
        source = STTSegment(1, "Hello", True)
        translated = TranslatedSegment(source, "Hallo", "translation", 1, 5)
        kwargs["on_segment"](source)
        now[0] = origin + 7
        kwargs["on_audio"](SynthesizedSegment(translated, b"fake", "wav", "tts", 2, 7))
        now[0] = origin + 15
        return [translated]

    monkeypatch.setattr(cascade, "run_streaming_cascade", run)
    result = cascade.transcribe_streaming(
        str(path), str(tmp_path / "result.json"), source_lang="en", target_lang="de",
        enable_tts=True, warm_up=warm_up,
    )
    assert result["time_to_first_audio_seconds"] == 3.0  # 7 - input start 4
    assert result["first_audio_available_at_seconds"] == 7.0
    assert result["measured_elapsed_seconds"] == 15.0
    assert result["setup_seconds"] == 2.0
    assert result["warm_up_seconds"] == (5.0 if warm_up else 0.0)
    assert result["total_elapsed_seconds"] == (22.0 if warm_up else 17.0)
    assert result["warm_up_enabled"] is warm_up
    assert calls == (["warm_up"] if warm_up else []) + ["translation_closed", "tts_closed"]


@pytest.mark.parametrize("failure_stage", ["initialization", "warm_up", "processing"])
def test_both_providers_are_closed_on_setup_or_processing_failure(monkeypatch, tmp_path, failure_stage):
    from types import SimpleNamespace
    calls = []
    path = tmp_path / "input.wav"
    path.write_bytes(b"unused")

    def fail():
        raise RuntimeError("simulated failure")

    def translator():
        if failure_stage == "initialization":
            fail()
        return SimpleNamespace(
            name="translation", warm_up=fail if failure_stage == "warm_up" else lambda: None,
            close=lambda: calls.append("translation_closed"),
        )

    monkeypatch.setattr(cascade, "DeepLTranslationProvider", translator)
    monkeypatch.setattr(cascade, "ElevenLabsTTSProvider", lambda **k:
                        SimpleNamespace(name="tts", close=lambda: calls.append("tts_closed")))
    monkeypatch.setattr(cascade, "run_streaming_cascade", lambda *a, **k: fail())
    with pytest.raises(RuntimeError, match="simulated failure"):
        cascade.transcribe_streaming(str(path), source_lang="en", target_lang="de",
        enable_tts=True, warm_up=True)
    assert calls == (["translation_closed"] if failure_stage != "initialization" else []) + ["tts_closed"]


def test_canonical_composition_requires_explicit_languages(tmp_path):
    with pytest.raises(TypeError):
        cascade.transcribe_streaming(str(tmp_path / "unused.wav"))


def test_cli_forwards_warm_up_and_tts_timeout(monkeypatch):
    import sys
    calls = []
    monkeypatch.setattr(cascade, "transcribe_streaming", lambda *a, **k: calls.append(k))
    monkeypatch.setattr(sys, "argv", ["streaming", "input.wav", "--source-lang", "ru",
                                    "--target-lang", "de", "--tts", "--warm-up",
                                    "--tts-timeout", "8"])
    cascade.main()
    assert calls[0]["warm_up"] is True
    assert calls[0]["tts_timeout_seconds"] == 8.0
    assert calls[0]["source_lang"] == "ru"
    assert calls[0]["target_lang"] == "de"


def test_cli_requires_explicit_language_direction(monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["streaming", "input.wav"])
    with pytest.raises(SystemExit) as caught:
        cascade.main()
    assert caught.value.code == 2


def test_wrapper_requires_explicit_language_direction():
    with pytest.raises(TypeError):
        i_deepgram_streaming.transcribe_streaming('unused.wav')


def test_vectorized_stereo_conversion_preserves_pcm16_and_avoids_overflow():
    import struct
    data = struct.pack('<8h', 32767, 32767, -32768, -32768, -3, 0, 100, -100)
    result = i_deepgram_streaming.to_mono(data, 2)
    assert struct.unpack('<4h', result) == (32767, -32768, -2, 0)
    with pytest.raises(ValueError):
        i_deepgram_streaming.to_mono(b'abc', 2)


def test_skipped_translation_metadata_is_persisted(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.benchmark import streaming_deepgram_deepl as cascade
    from app.core.models import STTSegment
    path = tmp_path / 'input.wav'
    path.write_bytes(b'fake-input')
    metadata = SimpleNamespace(audio_started_at_seconds=0, audio_finished_at_seconds=1,
        original_channels=1, sample_rate=24000, audio_duration_seconds=1, chunks_sent=1, request_id='fake')
    class STT:
        name = 'fake'
        def __init__(self, **kwargs):
            self.metadata = metadata
        def stream(self, audio_path, on_segment, **kwargs):
            on_segment(STTSegment(1, 'filler', True))
    class Translation:
        name = 'fake'
        def translate(self, *args, **kwargs):
            return ''
        def close(self):
            pass
    monkeypatch.setattr(cascade, 'DeepgramStreamingProvider', STT)
    monkeypatch.setattr(cascade, 'DeepLTranslationProvider', Translation)
    out = tmp_path / 'report.json'
    cascade.transcribe_streaming(str(path), str(out), source_lang='de', target_lang='en')
    saved = json.loads(out.read_text())
    assert saved['skipped_segments'] == [{'segment_id': 1, 'reason': 'empty_translation', 'status': 'skipped'}]
    assert saved['translated_segments'] == 0
