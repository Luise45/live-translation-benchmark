"""
Cut full dialogue recordings into turn files using Audacity labels.

purpose: preparation step, run manually once per dialogue. Writes one
24 kHz mono WAV per labelled turn.

used by:
- command line (manual preparation)

uses:
- data_prep/audio_io.py

does not contain:
- degradations
- anything the runner calls during a benchmark run
"""

from pathlib import Path


def read_labels(labels_path: Path) -> list[tuple[float, float, str]]:
    """Read an Audacity label export (start, end, name per line).

    Unnamed labels are skipped with a warning.
    """
    raise NotImplementedError


def check_labels(labels: list[tuple[float, float, str]]) -> None:
    """Raise ValueError for missing speaker, duplicate names or turn numbers, and overlaps."""
    raise NotImplementedError


def cut_dialogue(audio_path: Path, labels_path: Path, out_dir: Path) -> list[Path]:
    """Cut the dialogue into turns, resample to 24 kHz and return the written file paths."""
    raise NotImplementedError
