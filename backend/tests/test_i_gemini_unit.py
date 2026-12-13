"""
Unit tests for integrations/i_gemini.py.

No internet and no API key needed: the websocket module is replaced by a fake.

Run (in folder backend/):
    uv run --locked python -m pytest tests/test_i_gemini_unit.py -v
"""

import base64
import importlib
import json
import queue
import sys
import threading
import types
import wave

import numpy as np
import pytest


class FakeTimeout(Exception):
    pass


class FakeClosed(Exception):
    pass


@pytest.fixture
def i_gemini(monkeypatch):
    """Imports i_gemini with a fake websocket module."""
    fake = types.ModuleType("websocket")
    fake.WebSocketTimeoutException = FakeTimeout
    fake.WebSocketConnectionClosedException = FakeClosed
    fake.create_connection = None  # set by the tests that need it
    monkeypatch.setitem(sys.modules, "websocket", fake)  # if websocket-client is missing
    module = importlib.import_module("app.integrations.i_gemini")
    monkeypatch.setattr(module, "websocket", fake)
    return module


def test_chunk_is_100_ms(i_gemini):
    assert i_gemini.CHUNK_FRAMES == 1600  # 16000 samples/s * 0.1 s


def test_elapsed_ms(i_gemini):
    assert i_gemini.elapsed_ms(2.5, 1.0) == 1500.0
    assert i_gemini.elapsed_ms(None, 1.0) is None
    assert i_gemini.elapsed_ms(2.0, None) is None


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


def test_check_input_audio_ok(i_gemini, tmp_path):
    path = write_wav(tmp_path / "in.wav", seconds=0.5)
    assert i_gemini.check_input_audio(path) == pytest.approx(0.5)


@pytest.mark.parametrize("rate, channels, seconds", [
    (24000, 1, 0.5),  # wrong sample rate
    (16000, 2, 0.5),  # stereo
    (16000, 1, 0.0),  # empty
])
def test_check_input_audio_wrong(i_gemini, tmp_path, rate, channels, seconds):
    path = write_wav(tmp_path / "in.wav", rate, channels, seconds)
    with pytest.raises(ValueError):
        i_gemini.check_input_audio(path)


def test_get_api_key(i_gemini, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  AQ.test-key  ")
    assert i_gemini.get_api_key() == "AQ.test-key"


def test_get_api_key_missing(i_gemini, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        i_gemini.get_api_key()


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

    def settimeout(self, timeout):
        pass


def test_receive_text_and_bytes(i_gemini):
    ws = ScriptedWebSocket(['{"a": 1}', b'{"b": 2}'])
    assert i_gemini.receive(ws) == {"a": 1}
    assert i_gemini.receive(ws) == {"b": 2}


def test_receive_timeout_returns_none(i_gemini):
    assert i_gemini.receive(ScriptedWebSocket([FakeTimeout])) is None


def test_receive_server_error(i_gemini):
    ws = ScriptedWebSocket(['{"error": {"message": "API key not valid"}}'])
    with pytest.raises(RuntimeError, match="API key not valid"):
        i_gemini.receive(ws)


def test_receive_closed_connection(i_gemini):
    with pytest.raises(ConnectionError):
        i_gemini.receive(ScriptedWebSocket([""]))


@pytest.mark.parametrize("target", ["en", "de"])
def test_build_setup_message(i_gemini, target):
    setup = i_gemini.build_setup_message(target)["setup"]
    assert setup["model"] == "models/gemini-3.5-live-translate-preview"
    config = setup["generationConfig"]
    assert config["responseModalities"] == ["AUDIO"]
    assert config["translationConfig"] == {
        "targetLanguageCode": target, "echoTargetLanguage": False}
    # transcriptions must be directly in setup (tested live with Gemini)
    assert setup["inputAudioTranscription"] == {}
    assert setup["outputAudioTranscription"] == {}
    assert "inputAudioTranscription" not in config


def test_connect_sends_key_in_header(i_gemini):
    calls = []
    i_gemini.websocket.create_connection = lambda url, **kw: calls.append((url, kw)) or "ws"
    assert i_gemini.connect("AQ.secret") == "ws"
    url, kwargs = calls[0]
    assert url == i_gemini.URL
    assert "AQ.secret" not in url
    assert kwargs["header"] == ["x-goog-api-key: AQ.secret"]


def test_start_session_waits_for_setup_complete(i_gemini):
    ws = ScriptedWebSocket([FakeTimeout, '{"other": {}}', '{"setupComplete": {}}'])
    i_gemini.start_session(ws, "de")
    assert ws.messages == []  # all three messages were read
    assert ws.sent[0]["setup"]["generationConfig"]["translationConfig"][
        "targetLanguageCode"] == "de"


def test_start_session_times_out(i_gemini, monkeypatch):
    """No setupComplete -> TimeoutError instead of waiting forever."""
    monkeypatch.setattr(i_gemini, "SETUP_TIMEOUT_S", 0.2)

    class SilentServer(ScriptedWebSocket):
        def recv(self):
            raise FakeTimeout()

    with pytest.raises(TimeoutError, match="setupComplete"):
        i_gemini.start_session(SilentServer([]), "de")


def test_audio_message(i_gemini):
    audio = i_gemini.audio_message(b"\x01\x02\x03\x04")["realtimeInput"]["audio"]
    assert audio["mimeType"] == "audio/pcm;rate=16000"
    assert base64.b64decode(audio["data"]) == b"\x01\x02\x03\x04"


def test_send_audio_streams_chunks(i_gemini, tmp_path):
    ws = ScriptedWebSocket([])
    timing, errors = {}, []
    path = write_wav(tmp_path / "in.wav", seconds=0.3)

    i_gemini.send_audio(ws, path, timing, threading.Event(), errors)

    chunks = [m["realtimeInput"]["audio"] for m in ws.sent if "audio" in m["realtimeInput"]]
    assert len(chunks) == 3
    assert all(len(base64.b64decode(c["data"])) == 3200 for c in chunks)
    assert ws.sent[-1] == {"realtimeInput": {"audioStreamEnd": True}}
    assert timing["input_end"] >= timing["input_start"]
    assert errors == []


def test_handle_event_collects_audio(i_gemini):
    timing, collected = {}, i_gemini.new_collected()
    data = base64.b64encode(b"\x00\x01" * 10).decode()
    event = {"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": data}}]}}}

    i_gemini.handle_event(event, 1.0, timing, collected)
    i_gemini.handle_event(event, 2.0, timing, collected)

    assert len(collected["audio"]) == 2
    assert timing["first_output_audio"] == 1.0
    assert timing["last_output_audio"] == 2.0


def test_has_speech(i_gemini):
    silence = b"\x00\x00" * 100
    loud = (b"\x00\x00" * 99) + (3000).to_bytes(2, "little", signed=True)
    assert i_gemini.has_speech(silence) is False
    assert i_gemini.has_speech(loud) is True


def test_handle_event_marks_only_speech(i_gemini):
    timing, collected = {}, i_gemini.new_collected()
    loud = base64.b64encode((2000).to_bytes(2, "little", signed=True) * 10).decode()
    quiet = base64.b64encode(b"\x00\x00" * 10).decode()
    for data, at in [(loud, 1.0), (quiet, 2.0)]:
        event = {"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": data}}]}}}
        i_gemini.handle_event(event, at, timing, collected)
    assert timing["first_speech_audio"] == 1.0
    assert timing["last_speech_audio"] == 1.0  # silence does not count as speech
    assert timing["last_output_audio"] == 2.0


def test_handle_event_collects_transcripts(i_gemini):
    timing, collected = {}, i_gemini.new_collected()
    i_gemini.handle_event({"serverContent": {"inputTranscription": {"text": "Hallo "}}},
                          1.0, timing, collected)
    i_gemini.handle_event({"serverContent": {"outputTranscription": {"text": "Hello "}}},
                          1.1, timing, collected)
    i_gemini.handle_event({"setupComplete": {}}, 1.2, timing, collected)  # ignored

    assert collected["source_transcript"] == ["Hallo "]
    assert collected["translated_transcript"] == ["Hello "]
    assert collected["audio"] == []


def test_is_finished(i_gemini):
    idle = i_gemini.IDLE_TIMEOUT_S
    assert i_gemini.is_finished({"input_end": None}, 100.0) is False
    assert i_gemini.is_finished({"input_end": 10.0}, 10.0 + idle / 2) is False
    assert i_gemini.is_finished({"input_end": 10.0}, 10.0 + idle + 1) is True
    # speech still arrives shortly before "now" -> not finished
    assert i_gemini.is_finished(
        {"input_end": 10.0, "last_speech_audio": 13.0}, 13.0 + idle / 2) is False
    # only silence arrives -> finished, even if audio is still coming
    assert i_gemini.is_finished(
        {"input_end": 10.0, "last_output_audio": 99.0}, 10.0 + idle + 1) is True


def test_is_finished_max_wait(i_gemini):
    timing = {"input_end": 0.0, "last_output_audio": 999.0}
    assert i_gemini.is_finished(timing, i_gemini.MAX_WAIT_AFTER_INPUT_S + 1) is True
    assert i_gemini.hit_max_wait(timing, i_gemini.MAX_WAIT_AFTER_INPUT_S + 1) is True
    assert i_gemini.hit_max_wait(timing, 1.0) is False


def test_write_output_wav(i_gemini, tmp_path):
    path = tmp_path / "out.wav"
    i_gemini.write_output_wav(path, [b"\x00\x00" * 12000, b"\x00\x00" * 12000])
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (1, 24000, 24000)


def test_build_latency(i_gemini):
    timing = {"input_start": 1.0, "input_end": 5.0, "first_output_audio": 1.6,
              "first_speech_audio": 1.9, "last_output_audio": 9.4,
              "last_speech_audio": 5.5, "session_end": 9.5}
    latency = i_gemini.build_latency(timing, 4.0)
    assert latency["first_audio_latency_ms"] == pytest.approx(900.0)  # first speech
    assert latency["first_any_audio_latency_ms"] == pytest.approx(600.0)
    assert latency["completion_lag_ms"] == pytest.approx(500.0)
    assert latency["input_duration_seconds"] == 4.0
    assert latency["idle_wait_ms"] == pytest.approx(4000.0)
    assert latency["timed_out"] is False


def test_build_latency_marks_timeout(i_gemini):
    timing = {"input_end": 0.0, "timed_out": True}
    assert i_gemini.build_latency(timing, 1.0)["timed_out"] is True


class FakeGeminiServer:
    """Answers like the Gemini Live API: setupComplete, transcripts, audio."""

    def __init__(self, error=None, loud=True):
        self.loud = loud  # True: speech-like audio, False: only silence
        self.sent = []
        self.error = error
        self.q = queue.Queue()
        self.timeout = 30
        self.first_chunk = True
        self.closed = False

    def send(self, message):
        event = json.loads(message)
        self.sent.append(event)
        if "setup" in event:
            reply = {"error": {"message": self.error}} if self.error else {"setupComplete": {}}
            self.q.put(json.dumps(reply))
            return
        audio = event.get("realtimeInput", {}).get("audio")
        if not audio:
            return
        if self.first_chunk:
            self.first_chunk = False
            self.q.put(json.dumps({"serverContent": {"inputTranscription": {"text": "Guten Tag"}}}))
            self.q.put(json.dumps({"serverContent": {"outputTranscription": {"text": "Good afternoon"}}}))
        # "translated" audio: 24 kHz silence, same length as the 16 kHz input chunk
        samples = len(base64.b64decode(audio["data"])) // 2
        sample = (2000).to_bytes(2, "little", signed=True) if self.loud else b"\x00\x00"
        out = sample * (samples * 3 // 2)
        self.q.put(json.dumps({"serverContent": {"modelTurn": {"parts": [
            {"inlineData": {"data": base64.b64encode(out).decode()}}]}}}).encode())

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
def fast(i_gemini, monkeypatch):
    """Short waiting times and a fake API key."""
    monkeypatch.setattr(i_gemini, "IDLE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(i_gemini, "RECV_POLL_S", 0.05)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return i_gemini


def test_translate_full_session(fast, tmp_path):
    server = FakeGeminiServer()
    fast.websocket.create_connection = lambda url, **kw: server
    output = tmp_path / "out.wav"

    source, translated, latency = fast.translate(
        write_wav(tmp_path / "in.wav", seconds=0.5), output, "en")

    assert source == "Guten Tag"
    assert translated == "Good afternoon"
    assert latency["first_audio_latency_ms"] is not None
    assert latency["input_duration_seconds"] == 0.5
    with wave.open(str(output)) as w:
        assert w.getframerate() == 24000
        assert w.getnframes() == 12000  # 0.5 s at 24 kHz
    assert {"realtimeInput": {"audioStreamEnd": True}} in server.sent
    assert server.closed


def test_gemini_4_runner_saves_both_directions(fast, tmp_path, monkeypatch):
    from app.benchmark.runner import run_benchmark
    from app.core.models import BenchmarkCase, BenchmarkConfig

    servers = [FakeGeminiServer(), FakeGeminiServer()]
    connections = iter(servers)
    monkeypatch.setattr(fast.websocket, "create_connection", lambda *a, **kw: next(connections))
    cases = [
        BenchmarkCase(
            id=f"{source}-{target}",
            audio_path=write_wav(tmp_path / f"{source}.wav", rate=24000, seconds=0.15),
            source_language=source,
            target_language=target,
        )
        for source, target in [("de", "en"), ("en", "de")]
    ]
    output_dir = tmp_path / "results"

    records = run_benchmark(BenchmarkConfig(
        candidates=["gemini_4_live_translate"], cases=cases, output_dir=output_dir,
    ))

    run_dir, = output_dir.iterdir()
    rows = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == len(rows) == len(cases)
    for row, server, case in zip(rows, servers, cases, strict=True):
        stored = json.loads(row)
        assert stored["error"] is None
        assert stored["case_id"] == case.id
        result = stored["result"]
        assert result["model"] == "gemini-4-live-translate"
        assert result["target_language"] == case.target_language
        setup = server.sent[0]["setup"]
        assert setup["model"] == "models/gemini-4-live-translate"
        assert setup["generationConfig"]["translationConfig"]["targetLanguageCode"] == case.target_language
        input_chunks = [event["realtimeInput"]["audio"] for event in server.sent[1:-1]]
        assert [len(base64.b64decode(chunk["data"])) for chunk in input_chunks] == [3200, 1600]
        assert all(chunk["mimeType"] == "audio/pcm;rate=16000" for chunk in input_chunks)
        assert server.sent[-1] == {"realtimeInput": {"audioStreamEnd": True}}
        assert server.closed

        timing = result["metadata"]["latency"]["timestamps_monotonic_s"]
        assert timing["input_end"] >= timing["input_start"]
        assert timing["last_output_audio"] >= timing["first_output_audio"] >= timing["input_start"]
        with wave.open(str(run_dir / stored["audio_file"]), "rb") as audio:
            assert audio.getframerate() == 24000
            assert audio.getnframes() == 3600


def test_translate_same_input_and_output(fast, tmp_path):
    path = write_wav(tmp_path / "in.wav")
    with pytest.raises(ValueError, match="different"):
        fast.translate(path, path, "en")


def test_translate_server_error(fast, tmp_path):
    server = FakeGeminiServer(error="API key not valid")
    fast.websocket.create_connection = lambda url, **kw: server
    with pytest.raises(RuntimeError, match="API key not valid"):
        fast.translate(write_wav(tmp_path / "in.wav"), tmp_path / "out.wav", "en")
    assert server.closed


def test_translate_only_silence_is_an_error(fast, tmp_path):
    server = FakeGeminiServer(loud=False)
    fast.websocket.create_connection = lambda url, **kw: server
    with pytest.raises(RuntimeError, match="only silence"):
        fast.translate(write_wav(tmp_path / "in.wav", seconds=0.2), tmp_path / "out.wav", "en")


def test_translate_without_audio(fast, tmp_path):
    server = FakeGeminiServer()
    server.send = lambda message: (
        server.q.put('{"setupComplete": {}}') if "setup" in json.loads(message) else None)
    fast.websocket.create_connection = lambda url, **kw: server
    with pytest.raises(RuntimeError, match="without translated audio"):
        fast.translate(write_wav(tmp_path / "in.wav", seconds=0.2), tmp_path / "out.wav", "en")


def test_translate_stops_when_only_silence_comes(fast, tmp_path, monkeypatch):
    """Like the real Gemini: after the translation it keeps sending silence.
    We must stop IDLE_TIMEOUT_S after the last speech, not at MAX_WAIT."""
    import time
    monkeypatch.setattr(fast, "MAX_WAIT_AFTER_INPUT_S", 10.0)
    server = FakeGeminiServer()
    original_send = server.send
    loud = base64.b64encode((2000).to_bytes(2, "little", signed=True) * 2400).decode()
    silent = base64.b64encode(b"\x00\x00" * 2400).decode()

    def send(message):
        event = json.loads(message)
        if "audio" in event.get("realtimeInput", {}):
            server.q.put(json.dumps({"serverContent": {"modelTurn": {"parts": [
                {"inlineData": {"data": loud}}]}}}))
            return
        original_send(message)
        if event.get("realtimeInput", {}).get("audioStreamEnd"):
            def endless_silence():
                while not server.closed:
                    server.q.put(json.dumps({"serverContent": {"modelTurn": {"parts": [
                        {"inlineData": {"data": silent}}]}}}))
                    time.sleep(0.02)
            threading.Thread(target=endless_silence, daemon=True).start()

    server.send = send
    fast.websocket.create_connection = lambda url, **kw: server

    start = time.perf_counter()
    _, _, latency = fast.translate(
        write_wav(tmp_path / "in.wav", seconds=0.3), tmp_path / "out.wav", "de")

    assert time.perf_counter() - start < 3.0  # not the 10 s maximum
    assert latency["completion_lag_ms"] < 1000
    # the WAV ends with the last speech (3 loud chunks of 0.1 s), silence is cut
    with wave.open(str(tmp_path / "out.wav")) as w:
        assert w.getnframes() == 3 * 2400
    assert latency["received_output_seconds"] > 0.3  # silence was received (billed)
