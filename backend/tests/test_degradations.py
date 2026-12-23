"""Tests for data_prep/degradations.py. Run: uv run pytest tests/test_degradations.py"""

import numpy as np
import pytest

from app.benchmark.data_prep.degradations import apply_volume

SR = 24_000


def tone(seconds, freq=440, amp=0.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def test_apply_volume_peak():
    """Volume should normalize to -1 dBFS and then apply the gain."""
    audio = tone(1)
    
    # Apply -20 dB gain
    out = apply_volume(audio, SR, {"gain_db": -20}, 42)
    
    # Calculate peak in dBFS
    peak = np.max(np.abs(out))
    peak_dbfs = 20 * np.log10(peak + 1e-12)
    
    # Original was normalized to -1 dBFS, then -20 dB applied -> -21 dBFS
    assert peak_dbfs == pytest.approx(-21, abs=0.05)


def test_apply_volume_silent_audio():
    """Silent audio should remain silent and not cause division by zero."""
    audio = np.zeros(SR)
    out = apply_volume(audio, SR, {"gain_db": -20}, 42)
    
    assert np.all(out == 0.0)