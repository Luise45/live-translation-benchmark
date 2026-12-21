"""
Content checks: do critical facts survive the translation?

purpose: check entities using the metadata fields

used by:
- performance_checks/score.py
"""


def entities(records: list[dict], references: dict[str, dict]) -> dict:
    """Check names, numbers, amounts, contract numbers and IBANs in the translation.

    accepted_target_variants from the metadata count as correct.
    """
    raise NotImplementedError
