"""
Content checks: do critical facts survive the translation?

purpose: check entities, negations and terminology using the metadata fields
critical_information and terminology.

used by:
- performance_checks/evaluate_run.py
"""


def entities(records: list[dict], references: dict[str, dict]) -> dict:
    """Check names, numbers, amounts, contract numbers and IBANs in the translation.

    accepted_target_variants from the metadata count as correct.
    """
    raise NotImplementedError


def negation(records: list[dict], references: dict[str, dict]) -> dict:
    """Check that negations are preserved (negation minimal pairs)."""
    raise NotImplementedError


def terminology(records: list[dict], references: dict[str, dict]) -> dict:
    """Check that agreed terms are used in the translation."""
    raise NotImplementedError
