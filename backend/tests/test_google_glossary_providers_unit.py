"""Glossary terms in the Google STT and Translation providers with fake clients; no API calls."""

from types import SimpleNamespace

import pytest
from google.cloud.speech_v2.types import cloud_speech

from app.integrations import i_googleC_stt, i_googleC_translate


def phrases_of(config: cloud_speech.RecognitionConfig) -> list[str]:
    return [
        phrase.value
        for phrase_set in config.adaptation.phrase_sets
        for phrase in phrase_set.inline_phrase_set.phrases
    ]


# --- STT: speech adaptation ---


def test_recognition_config_sends_phrases_as_inline_phrase_set():
    config = i_googleC_stt.recognition_config(
        sample_rate=16000,
        language_code="de-DE",
        model="chirp_3",
        phrases=["Tarifwechsel", "Zählerstand"],
    )
    assert phrases_of(config) == ["Tarifwechsel", "Zählerstand"]
    assert config.language_codes == ["de-DE"]
    assert config.model == "chirp_3"


def test_recognition_config_has_no_adaptation_without_phrases():
    config = i_googleC_stt.recognition_config(
        sample_rate=16000, language_code="de-DE", model="chirp_3"
    )
    assert not cloud_speech.RecognitionConfig.pb(config).HasField("adaptation")


def test_recognition_config_rejects_more_phrases_than_google_accepts():
    phrases = [f"term {number}" for number in range(i_googleC_stt.MAX_PHRASES + 1)]
    with pytest.raises(ValueError, match="at most 1000"):
        i_googleC_stt.recognition_config(
            sample_rate=16000, language_code="de-DE", model="chirp_3", phrases=phrases
        )


def test_stt_provider_keeps_only_non_empty_phrases(monkeypatch):
    monkeypatch.setattr(i_googleC_stt, "SpeechClient", lambda **kwargs: object())
    provider = i_googleC_stt.GoogleStreamingSTTProvider(
        project="test-project", phrases=[" Tarifwechsel ", "", "  "]
    )
    assert provider.phrases == ["Tarifwechsel"]


# --- Translation: Cloud Translation glossary ---


class FakeTranslationClient:
    def __init__(self, **kwargs):
        self.requests = []

    def translate_text(self, request, timeout):
        self.requests.append(request)
        return SimpleNamespace(
            translations=[SimpleNamespace(translated_text="without glossary")],
            glossary_translations=[SimpleNamespace(translated_text="with glossary")],
        )


@pytest.fixture
def translation_client(monkeypatch):
    monkeypatch.setattr(
        i_googleC_translate.translate,
        "TranslationServiceClient",
        FakeTranslationClient,
    )


def test_translation_uses_the_glossary_and_its_result(translation_client):
    provider = i_googleC_translate.GoogleTranslationProvider(
        project="test-project", location="europe-west1", glossary_id="benchmark"
    )
    text = provider.translate(
        "Tarifwechsel", source_language="de", target_language="en"
    )
    request = provider.client.requests[0]
    assert request["glossary_config"] == {
        "glossary": "projects/test-project/locations/europe-west1/glossaries/benchmark",
        "ignore_case": True,
    }
    assert text == "with glossary"


def test_translation_without_glossary_sends_no_glossary_config(translation_client):
    provider = i_googleC_translate.GoogleTranslationProvider(
        project="test-project", location="europe-west1", glossary_id=" "
    )
    text = provider.translate("Hallo", source_language="de", target_language="en")
    assert "glossary_config" not in provider.client.requests[0]
    assert provider.glossary_id is None
    assert text == "without glossary"


def test_warm_up_does_not_use_the_glossary(translation_client):
    provider = i_googleC_translate.GoogleTranslationProvider(
        project="test-project", location="europe-west1", glossary_id="benchmark"
    )
    provider.warm_up()
    assert "glossary_config" not in provider.client.requests[0]
