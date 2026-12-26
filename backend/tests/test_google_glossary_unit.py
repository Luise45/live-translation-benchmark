"""Glossary use in the Google cascade with fake providers; no API calls."""

from types import SimpleNamespace

import pytest

from app.benchmark.glossary import Glossary, candidate_support, glossary_status
from tests.test_google_cascade_unit import (
    PRICES,
    FakeProvider,
    FakeSTT,
    FakeTranslate,
    FakeTTS,
    default_cascade,
    mod,
    wav,
)

GLOSSARY = Glossary(
    file="glossary.json",
    entries=(
        {"de": "Tarifwechsel", "en": "plan change"},
        {"de": "Zählerstand", "en": "meter reading"},
        {"de": "Kundennummer"},
    ),
)
STT_ONLY = Glossary(
    file="stt.json", entries=({"en": "postcode"}, {"de": "Zählerstand"})
)


# --- Cascade: terms per turn and status ---


@pytest.fixture
def google(monkeypatch, tmp_path):
    """Cascade with fake providers, as in test_google_cascade_unit."""
    FakeProvider.instances = []
    monkeypatch.delenv("CASCADE_SEGMENT_PAUSE_MS", raising=False)
    monkeypatch.setattr(mod, "_load_env", lambda: None)
    monkeypatch.setattr(mod, "load_price_config", lambda name: PRICES)
    monkeypatch.setattr(mod, "GoogleTTSProvider", FakeTTS)
    monkeypatch.setattr(mod, "GoogleStreamingSTTProvider", FakeSTT)
    monkeypatch.setattr(mod, "GoogleTranslationProvider", FakeTranslate)
    monkeypatch.setattr(
        mod, "run_cascade", lambda audio_path, **kw: default_cascade(**kw)
    )
    audio = tmp_path / "in.wav"
    audio.write_bytes(wav(100))
    return SimpleNamespace(audio=audio)


def stt_instance():
    return next(p for p in FakeProvider.instances if isinstance(p, FakeSTT))


def translate_instance():
    return next(p for p in FakeProvider.instances if isinstance(p, FakeTranslate))


def candidate(monkeypatch, glossary_id="benchmark"):
    if glossary_id is None:
        monkeypatch.delenv("GOOGLE_TRANSLATE_GLOSSARY_ID", raising=False)
    else:
        monkeypatch.setenv("GOOGLE_TRANSLATE_GLOSSARY_ID", glossary_id)
    return mod.CascadeCandidate()


def test_cascade_declares_stt_and_translation_support(google):
    support = candidate_support(mod.CascadeCandidate)
    assert (support.stt, support.translation) == (True, True)


def test_cascade_passes_source_terms_and_glossary_id(google, monkeypatch):
    cascade = candidate(monkeypatch)
    cascade.set_glossary(GLOSSARY)
    result = cascade.translate(google.audio, "de-DE", "en-US")

    assert stt_instance().kwargs["phrases"] == [
        "Tarifwechsel",
        "Zählerstand",
        "Kundennummer",
    ]
    assert translate_instance().kwargs["glossary_id"] == "benchmark"
    assert result.metadata["glossary_stt_terms"] == 3
    assert result.metadata["glossary_translation_terms"] == 2
    assert result.metadata["translate_glossary_id"] == "benchmark"


def test_direction_without_translation_pairs_does_not_use_the_glossary_id(
    google, monkeypatch
):
    cascade = candidate(monkeypatch)
    cascade.set_glossary(GLOSSARY)
    result = cascade.translate(google.audio, "de", "es")

    assert translate_instance().kwargs["glossary_id"] is None
    assert result.metadata["glossary_translation_terms"] == 0
    assert result.metadata["translate_glossary_id"] is None


def test_stt_only_glossary_works_without_glossary_id(google, monkeypatch):
    cascade = candidate(monkeypatch, glossary_id=None)
    cascade.set_glossary(STT_ONLY)
    cascade.translate(google.audio, "en", "de")

    assert stt_instance().kwargs["phrases"] == ["postcode"]
    assert translate_instance().kwargs["glossary_id"] is None
    status = glossary_status(STT_ONLY, candidate_support(cascade), "en", "de")
    assert (status["stt"], status["translation"]) == ("applied", "no_terms")


def test_glossary_with_translations_requires_glossary_id(google, monkeypatch):
    cascade = candidate(monkeypatch, glossary_id=None)
    with pytest.raises(ValueError, match="GOOGLE_TRANSLATE_GLOSSARY_ID"):
        cascade.set_glossary(GLOSSARY)


def test_glossary_with_too_many_terms_is_rejected_before_the_run(google, monkeypatch):
    cascade = candidate(monkeypatch)
    entries = tuple({"de": f"Begriff {number}"} for number in range(1001))
    with pytest.raises(ValueError, match="at most 1000"):
        cascade.set_glossary(Glossary(file="big.json", entries=entries))


def test_without_glossary_no_terms_are_sent(google, monkeypatch):
    result = candidate(monkeypatch).translate(google.audio, "de", "en")

    assert stt_instance().kwargs["phrases"] == []
    assert translate_instance().kwargs["glossary_id"] is None
    assert result.metadata["glossary_stt_terms"] == 0
