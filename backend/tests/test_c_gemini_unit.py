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

from app.candidates import c_gemini


@pytest.mark.parametrize("code, expected", [
    ("de", "de"), ("de-DE", "de"), ("en_US", "en"), ("deu", "de"),
    ("German", "de"), ("Englisch", "en"), ("tr", "tr"),
])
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
    assert info == {"converted": True, "original_sample_rate": rate,
                    "original_channels": channels}


def test_16k_mono_is_not_converted(tmp_path):
    source = write_wav(tmp_path / "in.wav", 16000, 1)
    prepared, info = c_gemini.prepare_audio(source, tmp_path)
    assert prepared == source
    assert info["converted"] is False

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
    assert info == {"converted": True, "original_sample_rate": rate,
                    "original_channels": channels}


def test_16k_mono_is_not_converted(tmp_path):
    source = write_wav(tmp_path / "in.wav", 16000, 1)
    prepared, info = c_gemini.prepare_audio(source, tmp_path)
    assert prepared == source
    assert info["converted"] is False

def test_cost_one_minute_in_and_out():
    # 60 s * 25 tokens = 1500 tokens each way
    # 1500 * 3.50 / 1e6 + 1500 * 21.00 / 1e6 = 0.00525 + 0.0315
    assert c_gemini.estimate_cost_usd(60, 60) == pytest.approx(0.03675)
    assert c_gemini.estimate_cost_usd(0, 0) == 0