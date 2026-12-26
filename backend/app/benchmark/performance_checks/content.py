"""
Content checks: do critical facts survive the translation?

purpose: check whether the facts and terms from the metadata fields
critical_information and terminology appear in the translated text.

used by:
- performance_checks/evaluate_run.py
"""

import re

from app.benchmark.text_normalization import normalize, number_word_method

# Minimum number of expected items per group for status VALID; below this a
# single hit or miss decides the value, so it is marked INSUFFICIENT_DATA.
MIN_ITEMS = 3

# Formatted values found by regex in normalised text (layer C). Regex keeps
# precision deterministic and testable; names and terms get recall only.
# Order matters: earlier patterns take their text span first, so the digits
# of an amount or IBAN are not counted again as NUMBER.
VALUE_PATTERNS = {
    "ACCOUNT_ID": re.compile(r"(?<![a-z0-9])[a-z]{2}\d{2}[a-z0-9]{10,30}(?![a-z0-9])"),
    "DATE": re.compile(r"(?<![a-z0-9])d\d{4}(?:y\d{4})?(?![a-z0-9])"),
    "AMOUNT": re.compile(r"(?<![\w])\d+ eur(?!\w)"),
    "TIME": re.compile(r"(?<![\d:])\d{1,2}:\d{2}(?![\d:])"),
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "NUMBER": re.compile(r"(?<![\w])\d{2,}(?![\w])"),  # two digits or more
}

# Default classes for entries without a formatted value.
STATEMENT_CLASS = "STATEMENT"
TERM_CLASS = "DOMAIN_TERM"
TEXT_CLASS = "TEXT"

# Entity classes from the specification (chapter 5), allowed in the metadata
# field entity_class. A typo raises an error instead of creating a new class.
ENTITY_CLASSES = {
    "PERSON_NAME",
    "COMPANY_NAME",
    "CONTRACT_ID",
    "CUSTOMER_ID",
    "ORDER_ID",
    "ACCOUNT_ID",
    "OTHER_ALPHANUMERIC_ID",
    "AMOUNT",
    "CURRENCY",
    "DATE",
    "TIME",
    "PHONE_NUMBER",
    "EMAIL",
    "ADDRESS",
    "PRODUCT_NAME",
    "SERVICE_NAME",
    "TARIFF_NAME",
    "DOMAIN_TERM",
}

# All classes an item can get: specification classes plus the fallbacks used
# when the format says nothing more (NUMBER, TEXT) and statements.
ALLOWED_CLASSES = ENTITY_CLASSES | {"NUMBER", TEXT_CLASS, STATEMENT_CLASS}

# Statements are no entities; their content is scored by translation accuracy
# (COMET). Their recall is shown, but they do not count in the macro-F1.
MACRO_F1_EXCLUDED = {STATEMENT_CLASS}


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
    # found items are removed first, so a number read in groups ("58 31 74")
    # does not count as three extra numbers
    for item in items:
        for candidate in item["candidates"]:
            normalized = normalize(candidate, language)
            if normalized:
                normalized_text = _candidate_pattern(normalized).sub(
                    lambda m: " " * len(m.group(0)), normalized_text
                )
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


def _checked_class(entity_class: str | None, item_id: str) -> str | None:
    """Return entity_class from the metadata; raise on names not in ALLOWED_CLASSES."""
    if entity_class and entity_class not in ALLOWED_CLASSES:
        raise ValueError(
            f"unknown entity_class {entity_class!r} in {item_id}; allowed: {sorted(ALLOWED_CLASSES)}"
        )
    return entity_class


def _collect_items(turn: dict) -> list[dict]:
    """Return all items to check for one turn.

    kind "value": critical fact with expected_value set
    kind "statement": critical fact with expected_value null
    kind "term": entry from terminology
    class: entity_class from the metadata if given, else derived from the
    format (value), STATEMENT (statement) or DOMAIN_TERM (term).
    format_class: the class derived from the format, used to assign false
    positives (a wrong number counts against CONTRACT_ID if the turn expects one).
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
                "class": _checked_class(fact.get("entity_class"), fact["id"])
                or derived,
                "format_class": derived,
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
                "class": _checked_class(
                    term.get("entity_class"), f"{turn['turn_id']}_term_{index:02d}"
                )
                or TERM_CLASS,
                "format_class": TERM_CLASS,
                "candidates": candidates,
            }
        )
    return items


def _candidate_pattern(normalized: str) -> re.Pattern:
    """Regex for one normalised candidate in normalised text.

    Numbers must not be part of a longer number ("20" does not match "2026").
    Between two digits, spaces and separators are allowed, so a number read
    in groups still matches ("58 31 74" for "583174").
    Words may be part of a longer word, so inflections and compounds still
    match ("cargo" in "cargos", "rechnung" in "handyrechnung").
    """
    pattern = ""
    for index, char in enumerate(normalized):
        pattern += re.escape(char)
        following = normalized[index + 1 : index + 2]
        if char.isdigit() and following.isdigit():
            pattern += r"[\s.,'\-]*"
    if normalized[0].isdigit():
        pattern = r"(?<![\d.,])" + pattern
    if normalized[-1].isdigit():
        pattern = pattern + r"(?![.,]?\d)"
    return re.compile(pattern)


def _find(item: dict, normalized_text: str, language: str) -> re.Match | None:
    """First match of any candidate of an item in the text, or None."""
    for candidate in item["candidates"]:
        normalized = normalize(candidate, language)
        if not normalized:
            continue
        match = _candidate_pattern(normalized).search(normalized_text)
        if match:
            return match
    return None


def _is_found(item: dict, normalized_text: str, language: str) -> bool:
    """True if any candidate appears in the text (see _candidate_pattern)."""
    return _find(item, normalized_text, language) is not None


def _class_counts(group: dict, entity_class: str, measured: bool) -> dict:
    """Counts of one entity class in an aggregated group, created on first use.

    measured: True if the class has a regex format, so false positives can be
    found and precision is measured (names, terms and statements: recall only).
    """
    counts = group["classes"].setdefault(
        entity_class,
        {"expected": 0, "found": 0, "false_positives": 0, "precision_measured": False},
    )
    counts["precision_measured"] = counts["precision_measured"] or measured
    return counts


def _finish_class(counts: dict) -> None:
    """Add recall, precision, F1 and status to the counts of one class.

    TP = found, FN = expected - found, FP = false_positives.
    - precision: None if not measured (names, terms, statements)
    - f1: 2PR / (P + R) if precision is measured, else recall;
      a class with only false positives (nothing expected) gets 0,
      so invented values are punished; nothing expected and nothing found: None
    - status from n = expected + false_positives (MIN_ITEMS)
    """
    found, expected, false_positives = (
        counts["found"],
        counts["expected"],
        counts["false_positives"],
    )
    measured = counts["precision_measured"]
    recall = found / expected if expected else None
    precision = (
        found / (found + false_positives)
        if measured and found + false_positives
        else None
    )
    if not measured:
        f1 = recall
    elif expected == 0:
        f1 = 0.0 if false_positives else None
    elif not precision or not recall:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    counts["recall"] = recall
    counts["precision"] = precision
    counts["f1"] = f1
    counts["status"] = _status(expected + false_positives)


def _macro_f1(group: dict) -> None:
    """Add the macro critical entity F1 (0-100) to an aggregated group.

    Mean of the class F1 values; every class counts the same, so a frequent
    class does not hide errors in a rare one. Statements are left out
    (MACRO_F1_EXCLUDED). Classes with little data count, but are listed in
    low_data_classes and set the status to INSUFFICIENT_DATA.
    """
    f1_values = {
        entity_class: counts["f1"]
        for entity_class, counts in group["classes"].items()
        if entity_class not in MACRO_F1_EXCLUDED and counts["f1"] is not None
    }
    low_data = sorted(
        c for c in f1_values if group["classes"][c]["status"] == "INSUFFICIENT_DATA"
    )
    group["macro_f1"] = (
        100 * sum(f1_values.values()) / len(f1_values) if f1_values else None
    )
    group["macro_f1_classes"] = sorted(f1_values)
    group["low_data_classes"] = low_data
    if not f1_values:
        group["macro_f1_status"] = "N/A"
    elif low_data:
        group["macro_f1_status"] = "INSUFFICIENT_DATA"
    else:
        group["macro_f1_status"] = "VALID"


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
    """Return the status for a count of expected items.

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
    precision for classes with a regex format.
    Layer D: F1 per class and the macro critical entity F1 (0-100) per group.

    Text source: result.translated_transcript (text_source "candidate"); a
    switch to an evaluation ASR transcript of the final audio follows separately.
    A missing transcript (None) is N/A; an empty one ("") is scored with all
    items missed, like in the translation quality checks.
    Records with an error are not scored (they belong to reliability).

    Returns {"aggregated": [...], "per_turn": [...]}; one aggregated entry per candidate,
    condition and language direction.
    """
    aggregated: dict[tuple, dict] = {}
    per_turn = []

    for record in records:
        reference = references.get(record["case_id"])
        result = record.get("result")
        # Languages come from the metadata: candidates store provider codes
        # ("DE", "en-US") that normalize() does not know. The result is only a
        # fallback for turns without reference.
        source = (reference or {}).get("source_language") or (result or {}).get(
            "source_language"
        )
        target = (reference or {}).get("target_language") or (result or {}).get(
            "target_language"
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
        if text is None:
            group["turns_no_text"] += 1
            per_turn.append({**turn_entry, "status": "N/A"})
            continue

        normalized_text = normalize(text, target)
        items = _collect_items(reference)
        missed = []
        for item in items:
            counts = group["counts"][item["kind"]]
            class_counts = _class_counts(
                group, item["class"], item["format_class"] in VALUE_PATTERNS
            )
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
        # A false positive counts against the class the turn expects for that
        # format. If several classes share a format (contract and customer
        # number), a missed one is preferred: a wrong number usually replaces
        # the right one.
        format_to_class = {}
        for item in sorted(items, key=lambda item: item["id"] not in missed):
            format_to_class.setdefault(item["format_class"], item["class"])
        for format_class, _ in false_positives:
            _class_counts(group, format_to_class.get(format_class, format_class), True)[
                "false_positives"
            ] += 1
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
        for counts in group["classes"].values():
            _finish_class(counts)
        _macro_f1(group)

    return {"aggregated": list(aggregated.values()), "per_turn": per_turn}
