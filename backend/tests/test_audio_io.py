"""Tests for data_prep/audio_io.py. Run: uv run pytest tests/test_audio_io.py"""

from pathlib import Path

import numpy as np
import soundfile as sf

from app.benchmark.data_prep.audio_io import TARGET_SR, load_mono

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