"""Glossary use in the Azure Live Interpreter candidate with a fake Speech SDK; no provider requests."""

import os
import wave

import pytest

from app.benchmark.glossary import Glossary, candidate_support, glossary_status
from app.candidates import c_azure_live_interpreter
from app.integrations import i_azure_live_interpreter as azure
from tests.fake_azure_sdk import fake_sdk, recognized, synthesized, wav_chunk

GLOSSARY = Glossary(
    file="glossary.json",
    entries=(
        {"de": "Tarifwechsel", "en": "plan change"},
        {"de": "Zählerstand"},
        {"en": "postcode"},
    ),
)


def finish(recognizer):
    recognizer.recognized.emit(recognized("Hello.", "Hallo."))
    recognizer.synthesizing.emit(synthesized(wav_chunk(b"\xe8\x03" * 160)))
    recognizer.session_stopped.emit(None)


@pytest.fixture
def candidate(monkeypatch, tmp_path):
    monkeypatch.setattr(c_azure_live_interpreter, "_load_env", lambda: None)
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-key")
    monkeypatch.setenv("AZURE_SPEECH_ENDPOINT", "wss://example")
    for name in [n for n in os.environ if n.startswith("AZURE_SPEECH_VOICE")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("AZURE_SPEECH_VOICE", "de-DE-KatjaNeural")
    sdk = fake_sdk(finish)
    monkeypatch.setattr(azure, "_sdk", lambda: sdk)
    audio = tmp_path / "input.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return sdk, audio


def test_candidate_supports_recognition_only():
    support = candidate_support(c_azure_live_interpreter.AzureLiveInterpreterCandidate)
    assert (support.stt, support.translation) == (True, False)


def test_candidate_sends_the_terms_of_the_source_language(candidate):
    sdk, audio = candidate
    interpreter = c_azure_live_interpreter.AzureLiveInterpreterCandidate()
    interpreter.set_glossary(GLOSSARY)

    result = interpreter.translate(audio, "de-DE", "en-US")

    assert sdk.created["phrase_list"].phrases == ["Tarifwechsel", "Zählerstand"]
    assert result.metadata["glossary_stt_terms"] == 2
    status = glossary_status(GLOSSARY, candidate_support(interpreter), "de", "en")
    assert (status["stt"], status["translation"]) == ("applied", "not_supported")


def test_candidate_without_glossary_sends_no_phrase_list(candidate):
    sdk, audio = candidate
    result = c_azure_live_interpreter.AzureLiveInterpreterCandidate().translate(
        audio, "de", "en"
    )

    assert "phrase_list" not in sdk.created
    assert result.metadata["glossary_stt_terms"] == 0


def test_glossary_over_the_limit_is_rejected_before_the_run(candidate):
    entries = tuple({"de": "x" * 1000 + str(number)} for number in range(71))
    with pytest.raises(ValueError, match="at most 70000 characters"):
        c_azure_live_interpreter.AzureLiveInterpreterCandidate().set_glossary(
            Glossary(file="big.json", entries=entries)
        )
