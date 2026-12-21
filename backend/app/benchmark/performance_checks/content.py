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
    A term is skipped if one of its accepted_translations is identical
    (ignoring case and spacing) to a candidate of a critical fact in the
    same turn, so the same text is not counted twice.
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


def _condition_label(condition: dict | None) -> str:
    """Return a readable label for the condition of a run.

    Used as part of the group key, so results with and without audio changes
    are counted separately. None (unmodified input) becomes "unmodified",
    otherwise "<factor>/<level>", e.g. "noise/stark".
    """
    if condition is None:
        return "unmodified"
    return f"{condition['factor']}/{condition['level']}"


def _status(expected: int) -> str:
    """Return the status for a count of expected items (decision E5).

    N/A: nothing to check in this group.
    INSUFFICIENT_DATA: fewer than MIN_ITEMS; value is reported but marked.
    VALID: enough items for a meaningful value.
    """
    if expected == 0:
        return "N/A"
    if expected < MIN_ITEMS:
        return "INSUFFICIENT_DATA"
    return "VALID"


def entities(records: list[dict], references: dict[str, dict]) -> dict:
    """Check which critical facts and terms appear in the translated text.

    Layer A: recall only (found / expected), compared without case and spacing
    differences. expected_value and accepted_target_variants count as correct.

    Text source: result.translated_transcript (decision E4, text_source "candidate").
    Records with an error are not scored (they belong to reliability).

    Returns {"aggregated": [...], "per_turn": [...]}; one aggregated entry per candidate,
    condition and language direction.
    """
    aggregated: dict[tuple, dict] = {}
    per_turn = []

    for record in records:
        reference = references.get(record["case_id"])
        result = record.get("result")
        source = (
            result["source_language"]
            if result
            else (reference or {}).get("source_language")
        )
        target = (
            result["target_language"]
            if result
            else (reference or {}).get("target_language")
        )
        key = (
            record["candidate"],
            _condition_label(record.get("condition")),
            f"{source}-{target}",
        )

        group = aggregated.setdefault(
            key,
            {
                "candidate": key[0],
                "condition": key[1],
                "direction": key[2],
                "text_source": "candidate",
                "turns_scored": 0,
                "turns_failed": 0,
                "turns_no_text": 0,
                "turns_missing_reference": 0,
                "counts": {
                    kind: {"expected": 0, "found": 0}
                    for kind in ("value", "statement", "term")
                },
            },
        )

        turn_entry = {
            "candidate": record["candidate"],
            "case_id": record["case_id"],
            "repetition": record.get("repetition"),
            "condition": key[1],
        }

        if reference is None:
            group["turns_missing_reference"] += 1
            per_turn.append({**turn_entry, "status": "MISSING"})
            continue
        if record.get("error") or result is None:
            group["turns_failed"] += 1
            per_turn.append({**turn_entry, "status": "FAILED"})
            continue
        text = result.get("translated_transcript")
        if not text:
            group["turns_no_text"] += 1
            per_turn.append({**turn_entry, "status": "N/A"})
            continue

        normalized_text = _normalize(text)
        missed = []
        for item in _collect_items(reference):
            counts = group["counts"][item["kind"]]
            counts["expected"] += 1
            if _is_found(item, normalized_text):
                counts["found"] += 1
            else:
                missed.append(item["id"])
        group["turns_scored"] += 1
        per_turn.append({**turn_entry, "status": "VALID", "missed": missed})

    for group in aggregated.values():
        for counts in group["counts"].values():
            counts["recall"] = (
                counts["found"] / counts["expected"] if counts["expected"] else None
            )
            counts["status"] = _status(counts["expected"])

    return {"aggregated": list(aggregated.values()), "per_turn": per_turn}
