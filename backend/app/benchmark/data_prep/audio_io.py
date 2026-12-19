"""
Audio input/output helpers for benchmark runs.

purpose: load turn audio as mono float, resample, and hand degraded audio to
candidates as a temporary WAV file that is deleted afterwards.

used by:
- benchmark/runner.py
- data_prep/degradations.py, data_prep/cut.py

does not contain:
- degradations (see degradations.py)
- permanent file output
"""

import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 24_000  # sample rate of the prepared turn files (mono PCM16)


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file, mix it down to mono and return (audio, sample_rate).

    Audio is returned as float in the range -1..1.
    """
    audio, sr = sf.read(path, dtype="float64", always_2d=True)
    return audio.mean(axis=1), sr


def resample(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Change the sample rate with polyphase resampling (e.g. 48 kHz noise -> 24 kHz)."""
    if sr_from == sr_to:
        return audio
    gcd = np.gcd(sr_from, sr_to)
    return resample_poly(audio, sr_to // gcd, sr_from // gcd)


@contextmanager
def temp_wav(audio: np.ndarray, sr: int) -> Generator[Path, None, None]:
    """Write audio to a temporary 24 kHz mono PCM16 WAV, yield its path, delete it afterwards.

    Needed because candidates expect a file path, not audio in memory.
    The file is removed even if the candidate call fails.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()  # close immediately so soundfile can open the file
    try:
        sf.write(tmp.name, audio, sr, subtype="PCM_16")
        yield Path(tmp.name)
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)
