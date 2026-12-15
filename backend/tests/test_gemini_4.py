import base64
import json
import wave
from queue import Queue
from unittest.mock import Mock

import pytest

from app.benchmark.runner import run_benchmark
from app.core.models import BenchmarkCase, BenchmarkConfig
from app.integrations import i_gemini


@pytest.fixture
def session(tmp_path, monkeypatch):
    path = tmp_path / "phone.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((2, 2, 8000, 0, "NONE", ""))
        audio.writeframes(b"\x00\x10" * 2400)  # 150 ms stereo

    ws = Mock()
    events = Queue()
    events.put(json.dumps({"setupComplete": {}}))

    def send(message):
        if json.loads(message).get("realtimeInput", {}).get("audioStreamEnd"):
            pcm = base64.b64encode(b"\x00\x10" * 2400).decode()
            events.put(
                json.dumps(
                    {
                        "serverContent": {
                            "modelTurn": {"parts": [{"inlineData": {"data": pcm}}]},
                            "outputTranscription": {"text": "Test"},
                        }
                    }
                )
            )
            events.put("")

    ws.send.side_effect = send
    ws.recv.side_effect = lambda: events.get(timeout=2)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.delenv("GEMINI_4_VOICE", raising=False)
    monkeypatch.setattr(i_gemini, "connect", lambda key: ws)
    return path, ws


def run_case(path, source="de", target="en"):
    case = BenchmarkCase("turn", path, source, target)
    config = BenchmarkConfig(
        ["gemini_4_live_translate"], [case], output_dir=path.parent
    )
    return run_benchmark(config)[0]


@pytest.mark.parametrize(
    "source,target,voice", [("de", "en", "Kore"), ("en", "de", "")]
)
def test_runner(session, monkeypatch, source, target, voice):
    path, ws = session
    monkeypatch.setenv("GEMINI_4_VOICE", voice)
    record = run_case(path, source, target)
    assert record.error is None, record.error
    ws.close.assert_called_once()
    setup, first, second, end = [json.loads(c.args[0]) for c in ws.send.call_args_list]
    assert setup["setup"]["model"] == "models/gemini-4-live-translate"
    config = setup["setup"]["generationConfig"]
    assert config["translationConfig"]["targetLanguageCode"] == target
    if voice:
        assert (
            config["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]
            == voice
        )
    else:
        assert "speechConfig" not in config
    assert "3.5" in i_gemini.build_setup_message(target)["setup"]["model"]
    for msg, size in [(first, 3200), (second, 1600)]:
        audio = msg["realtimeInput"]["audio"]
        assert audio["mimeType"] == "audio/pcm;rate=16000"
        assert len(base64.b64decode(audio["data"])) == size
    assert end == {"realtimeInput": {"audioStreamEnd": True}}

    file = next(path.parent.glob("*/results.jsonl"))
    saved = json.loads(file.read_text(encoding="utf-8"))
    with wave.open(str(file.parent / saved["audio_file"])) as wav:
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 2400
    result = saved["result"]
    assert result["model"] == "gemini-4-live-translate"
    assert result["translated_transcript"] == "Test"
    assert result["cost_usd"] == round(25 * (0.15 * 3.5 + 0.1 * 21) / 1e6, 6)
    meta = result["metadata"]
    assert meta["status"] == "ok"
    times = meta["raw_timestamps_s"]
    assert times["input_start"] < times["input_end"] <= times["first_speech_audio"]
    assert result["time_to_first_audio_ms"] >= 0
    assert meta["latency"]["completion_lag_ms"] >= 0


@pytest.mark.parametrize("timeout", [True, False])
def test_failed_session(session, monkeypatch, timeout):
    path, ws = session
    if timeout:
        monkeypatch.setattr(i_gemini, "SETUP_TIMEOUT_S", 0)
    else:
        ws.recv.side_effect = [json.dumps({"setupComplete": {}}), ""]
    record = run_case(path)
    assert record.error.startswith("TimeoutError" if timeout else "ConnectionError")
    assert record.audio_file is None
    ws.close.assert_called_once()
