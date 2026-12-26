"""
Speech recognition quality.

purpose: compare the recognised source text with the reference transcript.

used by:
- performance_checks/evaluate_run.py

uses:
- jiwer
"""


def wer(records: list[dict], references: dict[str, dict]) -> dict:
    """Return corpus-level WER of source_transcript against the reference transcript.

    Text normalisation (case, punctuation) must be documented.
    """
    raise NotImplementedError
