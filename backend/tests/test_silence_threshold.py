import os
import wave
from pathlib import Path

import numpy as np
import pytest

# Standard: "results" neben dem Ordner "backend".
WAV_DIR = Path(os.getenv("WAV_DIR", Path(__file__).resolve().parents[2] / "results"))
WAV_FILES = sorted(WAV_DIR.rglob("*.wav"))

THRESHOLDS = (100, 200, 500)  # 200 ist unser Wert, die anderen dienen dem Vergleich
MAX_SPREAD_MS = 50         

# Zeitpunkt des ersten Samples über dem Schwellwert in Millisekunden.
def onset_ms(samples: np.ndarray, rate: int, threshold: int) -> float:
    hits = np.flatnonzero(np.abs(samples) > threshold)
    assert hits.size, f"Kein Sample über Peak {threshold}"
    return hits[0] / rate * 1000


# Ein Testfall pro Datei; bei leerer Liste überspringt pytest den Test
@pytest.mark.parametrize("path", WAV_FILES, ids=lambda p: p.name)
def test_onset_is_stable_across_thresholds(path: Path) -> None:
    with wave.open(str(path), "rb") as wav:
        assert wav.getsampwidth() == 2 and wav.getnchannels() == 1
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    # int32, damit abs(-32768) nicht überläuft
    samples = np.frombuffer(raw, dtype="<i2").astype(np.int32)

    onsets = {t: onset_ms(samples, rate, t) for t in THRESHOLDS}
    spread = max(onsets.values()) - min(onsets.values())
    assert spread <= MAX_SPREAD_MS, f"Start hängt vom Schwellwert ab: {onsets}"