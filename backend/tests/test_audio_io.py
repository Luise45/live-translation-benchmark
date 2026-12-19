"""Tests for data_prep/audio_io.py. Run: uv run pytest tests/test_audio_io.py"""

from pathlib import Path

import numpy as np
import soundfile as sf

import pytest
from app.benchmark.data_prep.audio_io import TARGET_SR, load_mono, resample, temp_wav

SR = 24_000


def tone(seconds, freq=440, amp=0.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


# --- load_mono --------------------------------------------------------------

def test_load_mono_stereo_to_mono(tmp_path):
    """Stereo input should be averaged down to a single channel."""
    left = tone(1, 440, 0.5)
    right = tone(1, 440, 0.5)
    stereo = np.column_stack([left, right])
    path = tmp_path / "stereo.wav"
    sf.write(path, stereo, SR, subtype="PCM_16")

    audio, sr = load_mono(path)

    assert sr == SR
    assert audio.ndim == 1
    assert len(audio) == SR
    # Average of two identical channels equals the original
    assert np.allclose(audio, left, atol=1e-3)


def test_load_mono_returns_float_range(tmp_path):
    """Audio should be in the -1..1 float range."""
    path = tmp_path / "mono.wav"
    sf.write(path, tone(1), SR, subtype="PCM_16")

    audio, _ = load_mono(path)

    assert np.all(np.abs(audio) <= 1.0)


# --- resample ---------------------------------------------------------------

def test_resample_halves_length():
    """48 kHz -> 24 kHz should halve the number of samples."""
    audio = tone(1, sr=48_000)
    result = resample(audio, 48_000, 24_000)
    assert len(result) == 24_000


def test_resample_same_rate_is_identity():
    """Same input and output rate should return the array unchanged."""
    audio = tone(1)
    result = resample(audio, SR, SR)
    assert np.array_equal(result, audio)


def test_resample_upsampling():
    """24 kHz -> 48 kHz should double the number of samples."""
    audio = tone(1)
    result = resample(audio, 24_000, 48_000)
    assert len(result) == 48_000  


# --- temp_wav ---------------------------------------------------------------

def test_temp_wav_creates_valid_file():
    """temp_wav should write a valid WAV with correct sample rate and mono."""
    audio = tone(1)
    with temp_wav(audio, SR) as path:
        assert Path(path).exists()
        info = sf.info(path)
        assert info.samplerate == SR
        assert info.channels == 1


def test_temp_wav_deletes_after_context():
    """The temporary file must be gone after exiting the with-block."""
    audio = tone(1)
    with temp_wav(audio, SR) as path:
        captured = path
    assert not Path(captured).exists()


def test_temp_wav_deletes_on_exception():
    """The file must be cleaned up even if an exception occurs inside the block."""
    audio = tone(1)
    captured = None
    with pytest.raises(RuntimeError):
        with temp_wav(audio, SR) as path:
            captured = path
            raise RuntimeError("simulated candidate failure")
    assert not Path(captured).exists()