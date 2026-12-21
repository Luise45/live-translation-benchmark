"""
Content checks: do critical facts survive the translation?

purpose: check whether the facts and terms from the metadata fields
critical_information and terminology appear in the translated text.

used by:
- performance_checks/score.py
"""

# Minimum number of expected items per group for status VALID (decision E5).
MIN_ITEMS = 3


def _normalize(text: str) -> str:
    """Lower case and collapse whitespace, so comparisons ignore case and spacing."""
    return " ".join(text.casefold().split())


def _collect_items(turn: dict) -> list[dict]:
    """Return all items to check for one turn.

    kind "value": critical fact with expected_value set
    kind "statement": critical fact with expected_value null
    kind "term": entry from terminology

    candidates: every text that counts as found (expected_value plus variants).
    A term whose candidates overlap a critical fact is skipped (counted once).
    """
    items = []
    fact_candidates = set()
    for fact in turn.get("critical_information", []):
        expected = fact.get("expected_value")
        candidates = [
            c for c in [expected, *fact.get("accepted_target_variants", [])] if c
        ]
        items.append(
            {
                "id": fact["id"],
                "kind": "value" if expected is not None else "statement",
                "candidates": candidates,
            }
        )
        fact_candidates.update(_normalize(c) for c in candidates)

    for index, term in enumerate(turn.get("terminology", []), start=1):
        candidates = [c for c in term.get("accepted_translations", []) if c]
        if fact_candidates.intersection(_normalize(c) for c in candidates):
            continue
        items.append(
            {
                "id": f"{turn['turn_id']}_term_{index:02d}",
                "kind": "term",
                "candidates": candidates,
            }
        )
    return items


def _is_found(item: dict, normalized_text: str) -> bool:
    """True if any candidate of the item appears in the text."""
    return any(_normalize(c) in normalized_text for c in item["candidates"])


def entities(records: list[dict], references: dict[str, dict]) -> dict:
    """Check names, numbers, amounts, contract numbers and IBANs in the translation.

    accepted_target_variants from the metadata count as correct.
    """
    raise NotImplementedError
