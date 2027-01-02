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
    monkeypatch.setenv("GEMINI_4_GUIDANCE", "0")
    monkeypatch.setenv("GEMINI_4_TAIL_S", "0")
    monkeypatch.setenv("GEMINI_4_DIAGNOSTICS_DIR", "")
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
    assert "systemInstruction" not in setup["setup"]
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


def test_tail_and_full_recording(session, monkeypatch):
    path, ws = session
    monkeypatch.setenv("GEMINI_4_TAIL_S", "3")
    monkeypatch.setenv("GEMINI_4_DIAGNOSTICS_DIR", str(path.parent / "debug"))
    monkeypatch.setenv("GEMINI_4_VOICE", "Kore")
    # Speech arrives during padding, then a very quiet final chunk.
    events = Queue()
    events.put(json.dumps({"setupComplete": {}}))

    def send(message):
        item = json.loads(message).get("realtimeInput", {})
        if ws.send.call_count == 4 or item.get("audioStreamEnd"):
            sample = 100 if item.get("audioStreamEnd") else 2000
            data = base64.b64encode(sample.to_bytes(2, "little") * 2400).decode()
            events.put(
                json.dumps(
                    {
                        "serverContent": {
                            "modelTurn": {"parts": [{"inlineData": {"data": data}}]}
                        }
                    }
                )
            )
        if item.get("audioStreamEnd"):
            events.put("")

    ws.send.side_effect = send
    ws.recv.side_effect = lambda: events.get(timeout=6)
    record = run_case(path, "tr", "de")
    assert record.error is None, record.error
    messages = [json.loads(c.args[0]) for c in ws.send.call_args_list]
    assert len(messages[3:-1]) == 30
    for msg in messages[3:-1]:
        assert base64.b64decode(msg["realtimeInput"]["audio"]["data"]) == bytes(3200)
    assert messages[-1] == {"realtimeInput": {"audioStreamEnd": True}}
    result = record.result
    assert result.input_audio_duration_s == 0.15
    assert result.output_audio_duration_s == 0.1
    assert result.cost_usd == round(25 * (3.15 * 3.5 + 0.2 * 21) / 1e6, 6)
    meta = result.metadata
    assert meta["sent_input_duration_s"] == 3.15
    assert meta["voice"] == "Kore"
    timing = meta["raw_timestamps_s"]
    assert timing["input_end"] - timing["recording_end"] == pytest.approx(3, abs=0.3)
    assert meta["latency"]["completion_lag_ms"] >= 0
    assert meta["latency"]["completion_lag_after_stream_ms"] < 0
    debug = next((path.parent / "debug").iterdir())
    with wave.open(str(debug / "received.wav")) as audio:
        assert audio.getnframes() == 4800
        assert audio.readframes(4800).endswith(bytes([100, 0]) * 2400)
    chunks = json.loads((debug / "chunks.json").read_text())["chunks"]
    assert [c["speech"] for c in chunks] == [True, False]
    assert chunks[0]["received_at_s"] < chunks[1]["received_at_s"]


def test_invalid_tail_before_connect(session, monkeypatch):
    path, ws = session
    monkeypatch.setenv("GEMINI_4_TAIL_S", "-1")
    assert "GEMINI_4_TAIL_S" in run_case(path).error
    ws.send.assert_not_called()


def test_guidance_only_changes_session_instruction(session, monkeypatch):
    from app.candidates.c_gemini_4 import MODEL, TRANSLATION_GUIDANCE

    path, ws = session
    monkeypatch.setenv("GEMINI_4_GUIDANCE", "1")
    monkeypatch.setenv("GEMINI_4_VOICE", "Kore")
    record = run_case(path, "es", "de")
    assert record.error is None, record.error
    setup = json.loads(ws.send.call_args_list[0].args[0])["setup"]
    assert setup.pop("systemInstruction") == {"parts": [{"text": TRANSLATION_GUIDANCE}]}
    assert record.result.metadata["system_instruction"] == TRANSLATION_GUIDANCE
    assert not any(c.isdigit() for c in TRANSLATION_GUIDANCE)
    assert setup["generationConfig"].pop("speechConfig") == {
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}
    }
    assert setup == i_gemini.build_setup_message("de", model=MODEL)["setup"]
    assert "systemInstruction" not in i_gemini.build_setup_message("de")["setup"]


def glossary_candidate():
    from app.benchmark.glossary import Glossary
    from app.candidates.c_gemini_4 import Gemini4Candidate

    candidate = Gemini4Candidate()
    candidate.set_glossary(
        Glossary(
            file="glossary.json",
            entries=(
                {"de": "Tarifwechsel", "en": "plan change"},
                {"de": "Zählerstand"},
            ),
        )
    )
    return candidate


def sent_instruction(ws):
    setup = json.loads(ws.send.call_args_list[0].args[0])["setup"]
    return setup.get("systemInstruction", {}).get("parts", [{}])[0].get("text")


def test_glossary_pairs_are_sent_as_system_instruction(session):
    path, ws = session
    result = glossary_candidate().translate(path, "de", "en")

    expected = 'Always translate "Tarifwechsel" as "plan change".'
    assert sent_instruction(ws) == expected
    assert result.metadata["system_instruction"] == expected
    assert result.metadata["glossary_translation_terms"] == 1


def test_glossary_instruction_follows_the_guidance(session, monkeypatch):
    from app.candidates.c_gemini_4 import TRANSLATION_GUIDANCE

    path, ws = session
    monkeypatch.setenv("GEMINI_4_GUIDANCE", "1")
    glossary_candidate().translate(path, "de", "en")

    assert sent_instruction(ws) == (
        TRANSLATION_GUIDANCE + '\n\nAlways translate "Tarifwechsel" as "plan change".'
    )


def test_no_glossary_instruction_without_pairs_for_the_direction(session):
    path, ws = session
    result = glossary_candidate().translate(path, "de", "es")

    assert sent_instruction(ws) is None
    assert result.metadata["glossary_translation_terms"] == 0


def test_glossary_status_is_prompt_for_translation():
    from app.benchmark.glossary import Glossary, candidate_support, glossary_status
    from app.candidates.c_gemini_4 import Gemini4Candidate

    glossary = Glossary(file="g.json", entries=({"de": "Tarif", "en": "plan"},))
    status = glossary_status(glossary, candidate_support(Gemini4Candidate), "de", "en")
    assert (status["stt"], status["translation"]) == ("not_supported", "prompt")
