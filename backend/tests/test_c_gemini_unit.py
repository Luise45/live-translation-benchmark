"""
Unit tests for candidates/c_gemini.py.

i_gemini.translate() is replaced by a fake, so no API key is needed.
(The integration itself is tested in tests/test_i_gemini_unit.py.)

Run (in folder backend/):
    uv run --locked python -m pytest tests/test_c_gemini_unit.py -v
"""

import importlib
import sys
import types
import wave

import numpy as np
import pytest

from app.benchmark.costs import load_price_config
from app.candidates import c_gemini


@pytest.mark.parametrize(
    "code, expected",
    [
        ("de", "de"),
        ("de-DE", "de"),
        ("en_US", "en"),
        ("deu", "de"),
        ("German", "de"),
        ("Englisch", "en"),
        ("tr", "tr"),
        ("rus", "ru"),
        ("Russian", "ru"),
        ("ben", "bn"),
        ("Bengali", "bn"),
        ("est", "et"),
        ("Estonian", "et"),
        ("et-EE", "et"),
    ],
)
def test_language_codes(code, expected):
    assert c_gemini.to_gemini_language(code) == expected


@pytest.mark.parametrize("bad", ["", "  ", "xyz123", "d"])
def test_invalid_language_codes(bad):
    with pytest.raises(ValueError):
        c_gemini.to_gemini_language(bad)


def write_wav(path, rate, channels, seconds=1.0, freq=440):
    """Writes a small sine-tone WAV for tests."""
    t = np.arange(int(rate * seconds)) / rate
    frames = np.repeat(0.5 * np.sin(2 * np.pi * freq * t), channels)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((frames * 32767).astype("<i2").tobytes())
    return path


@pytest.mark.parametrize("rate, channels", [(48000, 2), (24000, 1), (8000, 1)])
def test_audio_becomes_16k_mono(tmp_path, rate, channels):
    source = write_wav(tmp_path / "in.wav", rate, channels, seconds=1.0)
    prepared, info = c_gemini.prepare_audio(source, tmp_path)
    with wave.open(str(prepared)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert abs(w.getnframes() - 16000) <= 1  # still 1 second long
    assert info == {
        "converted": True,
        "original_sample_rate": rate,
        "original_channels": channels,
    }


def test_16k_mono_is_not_converted(tmp_path):
    source = write_wav(tmp_path / "in.wav", 16000, 1)
    prepared, info = c_gemini.prepare_audio(source, tmp_path)
    assert prepared == source
    assert info["converted"] is False


def test_price_config_is_loaded_from_yaml():
    config = load_price_config("gemini_s2s")
    assert config is not None
    assert set(config["stages"]) == {"input_audio", "output_audio"}
    for stage in config["stages"].values():
        assert stage["billing"] == "tokens_per_million"
        assert stage["currency"] == "USD"
        assert stage["audio_tokens_per_second"] == 25


def test_cost_one_minute_in_and_out():
    # 60 s * 25 tokens = 1500 tokens each way
    # 1500 * 3.50 / 1e6 + 1500 * 21.00 / 1e6 = 0.00525 + 0.0315
    config = load_price_config("gemini_s2s")
    total, costs = c_gemini.estimate_cost_usd(60, 60, config)
    assert total == pytest.approx(0.03675)
    assert costs["stages"]["input_audio"]["cost"] == pytest.approx(0.00525)
    assert costs["stages"]["output_audio"]["cost"] == pytest.approx(0.0315)
    assert c_gemini.estimate_cost_usd(0, 0, config)[0] == 0


def test_cost_without_price_config_is_none():
    assert c_gemini.estimate_cost_usd(60, 60, None) == (None, None)


@pytest.fixture
def fake_i_gemini(monkeypatch):
    """Replaces i_gemini.translate with a fake and records the calls."""
    fake_ws = types.ModuleType("websocket")
    fake_ws.WebSocketTimeoutException = type("FakeTimeout", (Exception,), {})
    fake_ws.WebSocketConnectionClosedException = type("FakeClosed", (Exception,), {})
    monkeypatch.setitem(
        sys.modules, "websocket", fake_ws
    )  # if websocket-client is missing
    i_gemini = importlib.import_module("app.integrations.i_gemini")
    calls = []

    def fake_translate(audio_path, output_path, target_language, **options):
        with wave.open(str(audio_path)) as w:
            calls.append(
                {
                    "rate": w.getframerate(),
                    "channels": w.getnchannels(),
                    "target": target_language,
                    "system_instruction": options.get("system_instruction"),
                }
            )
        # 0.5 s translated "audio" at 24 kHz
        with wave.open(str(output_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(b"\x00\x00" * 12000)
        return (
            " Guten Tag ",
            " Good afternoon ",
            {
                "first_audio_latency_ms": 640.0,
                "idle_wait_ms": 10_000_000.0,
                "received_output_seconds": 2.0,
            },
        )

    monkeypatch.setattr(i_gemini, "translate", fake_translate)
    return calls


@pytest.mark.parametrize("source, target", [("de", "en"), ("en", "de")])
def test_both_directions(fake_i_gemini, tmp_path, source, target):
    audio = write_wav(tmp_path / "in.wav", 24000, 1, seconds=1.0)

    result = c_gemini.GeminiCandidate().translate(audio, source, target)

    # the integration got 16 kHz mono and the right target language
    assert fake_i_gemini == [
        {"rate": 16000, "channels": 1, "target": target, "system_instruction": None}
    ]

    # shared result format
    assert result.candidate == "gemini_s2s"
    assert result.provider == "google"
    assert result.architecture == "s2s"
    assert result.model == "gemini-3.5-live-translate-preview"
    assert (result.source_language, result.target_language) == (source, target)
    assert result.source_transcript == "Guten Tag"
    assert result.translated_transcript == "Good afternoon"
    assert result.translated_audio[:4] == b"RIFF"
    assert result.time_to_first_audio_ms == 640.0
    assert result.total_processing_time_ms == 0.0  # idle wait is not counted
    assert result.input_audio_duration_s == pytest.approx(1.0)
    assert result.output_audio_duration_s == pytest.approx(0.5)
    assert result.output_sample_rate == 24000
    # cost uses the received audio (2.0 s, billed), not the cut WAV (0.5 s)
    expected, _ = c_gemini.estimate_cost_usd(1.0, 2.0, load_price_config("gemini_s2s"))
    assert result.cost_usd == pytest.approx(expected)
    assert result.metadata["costs"]["complete"] is True
    assert result.metadata["audio_conversion"]["converted"] is True


def test_missing_audio_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        c_gemini.GeminiCandidate().translate(tmp_path / "nope.wav", "de", "en")


def test_invalid_language_stops_before_api(fake_i_gemini, tmp_path):
    audio = write_wav(tmp_path / "in.wav", 16000, 1)
    with pytest.raises(ValueError):
        c_gemini.GeminiCandidate().translate(audio, "de", "xyz123")
    assert fake_i_gemini == []  # integration was not called


def test_runner_knows_gemini():
    from app.benchmark.runner import available_candidates, load_candidate

    assert "gemini_s2s" in available_candidates()
    assert isinstance(load_candidate("gemini_s2s"), c_gemini.GeminiCandidate)


def test_glossary_pairs_are_sent_as_system_instruction(fake_i_gemini, tmp_path):
    from app.benchmark.glossary import Glossary

    glossary = Glossary(
        file="glossary.json",
        entries=(
            {"de": "Tarifwechsel", "en": "plan change"},
            {"de": "Zählerstand"},
        ),
    )
    candidate = c_gemini.GeminiCandidate()
    candidate.set_glossary(glossary)
    result = candidate.translate(
        write_wav(tmp_path / "in.wav", 16000, 1), "de-DE", "en-US"
    )

    assert fake_i_gemini[0]["system_instruction"] == (
        'Always translate "Tarifwechsel" as "plan change".'
    )
    assert result.metadata["glossary_translation_terms"] == 1


def test_no_instruction_without_pairs_for_the_direction(fake_i_gemini, tmp_path):
    from app.benchmark.glossary import Glossary

    candidate = c_gemini.GeminiCandidate()
    candidate.set_glossary(Glossary(file="g.json", entries=({"de": "Zählerstand"},)))
    result = candidate.translate(write_wav(tmp_path / "in.wav", 16000, 1), "de", "en")

    assert fake_i_gemini[0]["system_instruction"] is None
    assert result.metadata["glossary_translation_terms"] == 0


def test_glossary_status_is_prompt_for_translation():
    from app.benchmark.glossary import Glossary, candidate_support, glossary_status

    glossary = Glossary(file="g.json", entries=({"de": "Tarif", "en": "plan"},))
    support = candidate_support(c_gemini.GeminiCandidate)
    status = glossary_status(glossary, support, "de", "en")
    assert (status["stt"], status["translation"]) == ("not_supported", "prompt")
    assert glossary_status(glossary, support, "de", "es")["translation"] == "no_terms"
