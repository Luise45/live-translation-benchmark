"""Phrase list in the Azure Live Interpreter provider with a fake Speech SDK; no provider requests."""

import pytest

from app.integrations import i_azure_live_interpreter as azure
from tests.fake_azure_sdk import fake_sdk, recognized, synthesized, wav_chunk


def finish(recognizer):
    recognizer.recognized.emit(recognized("Hello.", "Hallo."))
    recognizer.synthesizing.emit(synthesized(wav_chunk(b"\xe8\x03" * 160)))
    recognizer.session_stopped.emit(None)


def run_translate(sdk, **kwargs):
    return azure.translate(
        b"\x00\x00" * 1600,
        "de-DE",
        key="test-key",
        endpoint="wss://example",
        voice_name="de-DE-KatjaNeural",
        sleep=lambda seconds: None,
        **kwargs,
    )


def test_phrases_are_added_to_the_recognizer_as_phrase_list(monkeypatch):
    sdk = fake_sdk(finish)
    monkeypatch.setattr(azure, "_sdk", lambda: sdk)

    run_translate(sdk, phrases=[" Tarifwechsel ", "", "Zählerstand"])

    phrase_list = sdk.created["phrase_list"]
    assert phrase_list.recognizer is sdk.created["recognizer"]
    assert phrase_list.phrases == ["Tarifwechsel", "Zählerstand"]


def test_no_phrase_list_without_phrases(monkeypatch):
    sdk = fake_sdk(finish)
    monkeypatch.setattr(azure, "_sdk", lambda: sdk)

    run_translate(sdk)

    assert "phrase_list" not in sdk.created


def test_phrase_list_over_the_character_limit_is_rejected():
    phrases = ["x" * 1000] * 71
    with pytest.raises(ValueError, match="at most 70000 characters"):
        azure.check_phrase_list(phrases)
