"""
Unit tests for candidates/c_deepl_voice.py.

i_deepl_voice.translate() is replaced by a fake, so no API key is needed.
(The integration itself is tested in tests/test_i_deepl_voice_unit.py.)

Run (in folder backend/):
    python -m pytest tests/test_c_deepl_voice_unit.py -v
"""

import importlib
import sys
import types
import wave

import numpy as np
import pytest

from app.candidates import c_deepl_voice


@pytest.mark.parametrize("code, expected", [
    ("de", "de"), ("de-DE", "de"), ("en_US", "en"), ("deu", "de"),
    ("German", "de"), ("Englisch", "en"), ("tr", "tr"),
    ("rus", "ru"), ("Bengali", "bn"), ("et-EE", "et"), ("no", "nb"),
])
def test_language_codes(code, expected):
    assert c_deepl_voice.to_deepl_language(code) == expected


@pytest.mark.parametrize("bad", ["", "  ", "xyz123", "d", "sw"])  # sw: not in DeepL Voice
def test_invalid_language_codes(bad):
    with pytest.raises(ValueError):
        c_deepl_voice.to_deepl_language(bad)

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
    prepared, info = c_deepl_voice.prepare_audio(source, tmp_path)
    with wave.open(str(prepared)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert abs(w.getnframes() - 16000) <= 1  # still 1 second long
    assert info == {"converted": True, "original_sample_rate": rate,
                    "original_channels": channels}


def test_16k_mono_is_not_converted(tmp_path):
    source = write_wav(tmp_path / "in.wav", 16000, 1)
    prepared, info = c_deepl_voice.prepare_audio(source, tmp_path)
    assert prepared == source
    assert info["converted"] is False

def test_price_config_is_valid():
    from app.benchmark.costs import load_price_config
    config = load_price_config("deepl_voice_s2s")
    assert config is not None
    stage = config["stages"]["s2s"]
    assert stage["billing"] == "audio_minutes"
    assert stage["currency"] == "USD"
    assert stage["unit_price"] > 0


def test_costs_one_minute():
    from app.benchmark.costs import load_price_config, total_usd
    config = load_price_config("deepl_voice_s2s")
    costs = c_deepl_voice.calculate_candidate_costs(60.0, config)
    assert costs["complete"] is True
    assert total_usd(costs) == pytest.approx(config["stages"]["s2s"]["unit_price"])


def test_costs_without_price_config():
    assert c_deepl_voice.calculate_candidate_costs(60.0, None) is None