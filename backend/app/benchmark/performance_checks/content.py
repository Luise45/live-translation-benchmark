"""
Content checks: do critical facts survive the translation?

purpose: check whether the facts and terms from the metadata fields
critical_information and terminology appear in the translated text.

used by:
- performance_checks/score.py
"""

import re

from app.benchmark.text_normalization import normalize, number_word_method

# Minimum number of expected items per group for status VALID (decision E5).
MIN_ITEMS = 3

# Formatted values found by regex in normalised text (layer C, decision E3).
# Order matters: earlier patterns take their text span first, so the digits
# of an amount or IBAN are not counted again as NUMBER.
VALUE_PATTERNS = {
    "IBAN": re.compile(r"(?<![a-z0-9])[a-z]{2}\d{2}[a-z0-9]{10,30}(?![a-z0-9])"),
    "DATE": re.compile(r"(?<![a-z0-9])d\d{4}(?:y\d{4})?(?![a-z0-9])"),
    "AMOUNT": re.compile(r"(?<![\w])\d+ eur(?!\w)"),
    "TIME": re.compile(r"(?<![\d:])\d{1,2}:\d{2}(?![\d:])"),
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "NUMBER": re.compile(r"(?<![\w])\d{2,}(?![\w])"),  # two digits or more
}

# Classes whose precision is measured; for all others only recall (decision E3).
PRECISION_CLASSES = set(VALUE_PATTERNS)

# Default classes for entries without a formatted value (decision E2).
STATEMENT_CLASS = "STATEMENT"
TERM_CLASS = "DOMAIN_TERM"
TEXT_CLASS = "TEXT"


def _extract_values(normalized_text: str) -> list[tuple[str, str]]:
    """Find formatted values in normalised text: [(class, value), ...].

    "2490 eur am d1101y2025, vertrag 583174" ->
    [("DATE", "d1101y2025"), ("AMOUNT", "2490 eur"), ("NUMBER", "583174")]
    """
    values = []
    for entity_class, pattern in VALUE_PATTERNS.items():
        for match in pattern.finditer(normalized_text):
            values.append((entity_class, match.group(0)))
        normalized_text = pattern.sub(lambda m: " " * len(m.group(0)), normalized_text)
    return values


def _derived_class(expected_value: str, language: str) -> str:
    """Class of a critical fact from the format of its expected value.

    The whole value must be one formatted value: "24,90 €" -> AMOUNT,
    "01.11.2025" -> DATE, "583174" -> NUMBER. Anything else ("Laura Neumann",
    "746281 – falsch") -> TEXT. The optional metadata field entity_class
    overrides this, because the format does not reveal the meaning
    (contract number or postal code, person or tariff name).
    """
    normalized = normalize(expected_value, language)
    for entity_class, pattern in VALUE_PATTERNS.items():
        if pattern.fullmatch(normalized):
            return entity_class
    return TEXT_CLASS


def _values_match(found: str, allowed: str) -> bool:
    """True if a value found in the text equals an allowed value.

    A date without year in the reference ("d1101") also allows the same
    day with a year ("d1101y2025").
    """
    return found == allowed or (
        allowed.startswith("d")
        and "y" not in allowed
        and found.startswith(allowed + "y")
    )


def _false_positives(
    normalized_text: str, items: list[dict], reference_translation: str, language: str
) -> list[tuple[str, str]]:
    """Formatted values in the text that are neither expected nor in the reference.

    Values from all candidates of the turn's items and from the reference
    translation are allowed: "12 monate" in the reference is not a false
    positive even if it is no critical fact.
    """
    allowed = [
        value
        for _, value in _extract_values(
            normalize(reference_translation or "", language)
        )
    ]
    for item in items:
        for candidate in item["candidates"]:
            allowed += [
                value for _, value in _extract_values(normalize(candidate, language))
            ]
    return [
        (entity_class, value)
        for entity_class, value in _extract_values(normalized_text)
        if not any(_values_match(value, a) for a in allowed)
    ]


def _collect_items(turn: dict) -> list[dict]:
    """Return all items to check for one turn.

    kind "value": critical fact with expected_value set
    kind "statement": critical fact with expected_value null
    kind "term": entry from terminology
    class: entity_class from the metadata if given, else derived from the
    format (value), STATEMENT (statement) or DOMAIN_TERM (term).
    candidates: every text that counts as found (expected_value plus variants).
    A term is skipped if one of its accepted_translations is identical
    (ignoring case and spacing) to a candidate of a critical fact in the
    same turn, so the same text is not counted twice.
    """
    language = turn.get("target_language", "")
    items = []
    fact_candidates = set()
    for fact in turn.get("critical_information", []):
        expected = fact.get("expected_value")
        candidates = [
            c for c in [expected, *fact.get("accepted_target_variants", [])] if c
        ]
        derived = (
            _derived_class(expected, language)
            if expected is not None
            else STATEMENT_CLASS
        )
        items.append(
            {
                "id": fact["id"],
                "kind": "value" if expected is not None else "statement",
                "class": fact.get("entity_class") or derived,
                "candidates": candidates,
            }
        )
        fact_candidates.update(normalize(c, language) for c in candidates)

    for index, term in enumerate(turn.get("terminology", []), start=1):
        candidates = [c for c in term.get("accepted_translations", []) if c]
        if fact_candidates.intersection(normalize(c, language) for c in candidates):
            continue
        items.append(
            {
                "id": f"{turn['turn_id']}_term_{index:02d}",
                "kind": "term",
                "class": term.get("entity_class") or TERM_CLASS,
                "candidates": candidates,
            }
        )
    return items


def _is_found(item: dict, normalized_text: str, language: str) -> bool:
    """True if any candidate appears in the text.

    Numbers must not be part of a longer number ("20" does not match "2026").
    Words may be part of a longer word, so inflections and compounds still
    match ("cargo" in "cargos", "rechnung" in "handyrechnung").
    """
    for candidate in item["candidates"]:
        normalized = normalize(candidate, language)
        if not normalized:
            continue
        pattern = re.escape(normalized)
        if normalized[0].isdigit():
            pattern = r"(?<!\d)" + pattern
        if normalized[-1].isdigit():
            pattern = pattern + r"(?!\d)"
        if re.search(pattern, normalized_text):
            return True
    return False


def _class_counts(group: dict, entity_class: str) -> dict:
    """Counts of one entity class in an aggregated group, created on first use."""
    return group["classes"].setdefault(
        entity_class, {"expected": 0, "found": 0, "false_positives": 0}
    )


def _finish_class(entity_class: str, counts: dict) -> None:
    """Add recall, precision and status to the counts of one class.

    TP = found, FN = expected - found, FP = false_positives.
    precision is None for classes without regex (names, terms, statements).
    """
    found, expected, false_positives = (
        counts["found"],
        counts["expected"],
        counts["false_positives"],
    )
    measured = entity_class in PRECISION_CLASSES
    counts["precision_measured"] = measured
    counts["recall"] = found / expected if expected else None
    counts["precision"] = (
        found / (found + false_positives)
        if measured and found + false_positives
        else None
    )
    counts["status"] = _status(expected)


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

    Layer A: recall (found / expected) per kind; expected_value and
    accepted_target_variants count as correct.
    Layer B: text and expected values are compared after normalize()
    (text_normalization.py: numbers, number words, dates, currency).
    Layer C: per entity class also false positives (formatted values in the
    text that are neither expected nor in the reference translation) and
    precision for the classes in PRECISION_CLASSES.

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
                "number_words": number_word_method(target),
                "turns_scored": 0,
                "turns_failed": 0,
                "turns_no_text": 0,
                "turns_missing_reference": 0,
                "counts": {
                    kind: {"expected": 0, "found": 0}
                    for kind in ("value", "statement", "term")
                },
                "classes": {},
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

        normalized_text = normalize(text, target)
        items = _collect_items(reference)
        missed = []
        for item in items:
            counts = group["counts"][item["kind"]]
            class_counts = _class_counts(group, item["class"])
            counts["expected"] += 1
            class_counts["expected"] += 1
            if _is_found(item, normalized_text, target):
                counts["found"] += 1
                class_counts["found"] += 1
            else:
                missed.append(item["id"])
        false_positives = _false_positives(
            normalized_text, items, reference.get("reference_translation"), target
        )
        for entity_class, _ in false_positives:
            _class_counts(group, entity_class)["false_positives"] += 1
        group["turns_scored"] += 1
        per_turn.append(
            {
                **turn_entry,
                "status": "VALID",
                "missed": missed,
                "false_positives": [value for _, value in false_positives],
            }
        )

    for group in aggregated.values():
        for counts in group["counts"].values():
            counts["recall"] = (
                counts["found"] / counts["expected"] if counts["expected"] else None
            )
            counts["status"] = _status(counts["expected"])
        for entity_class, counts in group["classes"].items():
            _finish_class(entity_class, counts)

    return {"aggregated": list(aggregated.values()), "per_turn": per_turn}
