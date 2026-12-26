"""
Translation quality metrics.

purpose: compare candidate translations with reference translations.

used by:
- performance_checks/evaluate_run.py

uses:
- sacrebleu (chrF)
- unbabel-comet (COMET family, optional dependency, imported inside the functions)
"""


def chrf(records: list[dict], references: dict[str, dict]) -> dict:
    """Return chrF of translated_transcript against reference_translation."""
    raise NotImplementedError


def comet(records: list[dict], references: dict[str, dict]) -> dict:
    """Return COMET scores (reference-based)."""
    raise NotImplementedError


def xcomet(records: list[dict], references: dict[str, dict]) -> dict:
    """Return XCOMET scores (reference-based, with error spans)."""
    raise NotImplementedError


def cometkiwi(records: list[dict], references: dict[str, dict]) -> dict:
    """Return COMETKiwi scores (reference-free quality estimation)."""
    raise NotImplementedError
