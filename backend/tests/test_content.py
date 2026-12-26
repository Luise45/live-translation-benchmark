"""Unit tests for performance_checks/content.py.

Layer A (recall), matching on normalised text, layer C (classes, false
positives, precision) and layer D (F1, macro-F1). Normalisation itself is
tested in test_text_normalization.py.
"""

import json
import os
from pathlib import Path

import pytest

from app.benchmark.performance_checks.content import entities
from app.benchmark.performance_checks.evaluate_run import load_references

TURN = {
    "turn_id": "t03",
    "source_language": "es",
    "target_language": "de",
    "reference_translation": "Laura Neumann. Die Vertragsnummer ist 583174.",
    "critical_information": [
        {
            "id": "t03_fact_01",
            "meaning": "Name der Kundin",
            "expected_value": "Laura Neumann",
            "accepted_target_variants": [],
        },
        {
            "id": "t03_fact_02",
            "meaning": "Vertragsnummer",
            "expected_value": "583174",
            "accepted_target_variants": ["fünf, acht, drei, eins, sieben, vier"],
        },
        {
            "id": "t03_fact_03",
            "meaning": "Keine Kündigung gewünscht",
            "expected_value": None,
            "accepted_target_variants": ["nicht kündigen"],
        },
    ],
    "terminology": [
        {
            "source_term": "número de contrato",
            "accepted_translations": ["Vertragsnummer"],
        },
        {"source_term": "nombre", "accepted_translations": ["Laura Neumann"]},
    ],
}
REFERENCES = {"d01_t03": TURN}


def _record(
    text, case_id="d01_t03", error=None, condition=None, repetition=1, target="de"
):
    result = None
    if error is None:
        result = {
            "source_language": "es",
            "target_language": target,
            "translated_transcript": text,
        }
    return {
        "candidate": "mock_s2s",
        "case_id": case_id,
        "repetition": repetition,
        "result": result,
        "error": error,
        "condition": condition,
    }


def _counts(output):
    return output["aggregated"][0]["counts"]


def test_all_items_found():
    text = "Laura Neumann. Die Vertragsnummer ist 583174. Ich will nicht kündigen."
    counts = _counts(entities([_record(text)], REFERENCES))
    assert (counts["value"]["found"], counts["value"]["expected"]) == (2, 2)
    assert (counts["statement"]["found"], counts["statement"]["expected"]) == (1, 1)
    assert (counts["term"]["found"], counts["term"]["expected"]) == (1, 1)


def test_wrong_number_is_missed():
    text = "Laura Neumann. Die Vertragsnummer ist 583147."
    output = entities([_record(text)], REFERENCES)
    assert output["per_turn"][0]["missed"] == ["t03_fact_02", "t03_fact_03"]


def test_variant_counts_as_found():
    text = "Laura Neumann, Nummer fünf, acht, drei, eins, sieben, vier."
    output = entities([_record(text)], REFERENCES)
    assert "t03_fact_02" not in output["per_turn"][0]["missed"]


def test_case_and_spacing_are_ignored():
    text = "laura   NEUMANN"
    output = entities([_record(text)], REFERENCES)
    assert "t03_fact_01" not in output["per_turn"][0]["missed"]


def test_term_identical_to_fact_is_counted_once():
    counts = _counts(entities([_record("x")], REFERENCES))
    # "Laura Neumann" is a fact and a term; only the term "Vertragsnummer" remains
    assert counts["term"]["expected"] == 1


def test_failed_run_is_not_scored():
    output = entities([_record(None, error="TIMEOUT")], REFERENCES)
    row = output["aggregated"][0]
    assert row["turns_failed"] == 1
    assert row["counts"]["value"]["expected"] == 0
    assert row["counts"]["value"]["recall"] is None
    assert output["per_turn"][0]["status"] == "FAILED"


def test_missing_text_is_na():
    output = entities([_record(None)], REFERENCES)
    assert output["aggregated"][0]["turns_no_text"] == 1
    assert output["per_turn"][0]["status"] == "N/A"


def test_empty_text_is_scored_with_all_items_missed():
    output = entities([_record("")], REFERENCES)
    assert output["aggregated"][0]["turns_scored"] == 1
    assert output["per_turn"][0]["status"] == "VALID"
    assert len(output["per_turn"][0]["missed"]) == 4


def test_language_falls_back_to_metadata():
    record = _record("Laura Neumann")
    del record["result"]["source_language"], record["result"]["target_language"]
    output = entities([record], REFERENCES)
    assert output["aggregated"][0]["direction"] == "es-de"


def test_provider_language_codes_are_ignored():
    record = _record("Laura Neumann, fünf, acht, drei, eins, sieben, vier")
    record["result"]["source_language"], record["result"]["target_language"] = (
        "ES",
        "DE",
    )
    output = entities([record], REFERENCES)
    assert output["aggregated"][0]["direction"] == "es-de"
    assert output["aggregated"][0]["number_words"] == "text2num"
    assert "t03_fact_02" not in output["per_turn"][0]["missed"]


def test_unknown_case_id_is_missing():
    output = entities([_record("x", case_id="d99_t01")], REFERENCES)
    assert output["aggregated"][0]["turns_missing_reference"] == 1
    assert output["per_turn"][0]["status"] == "MISSING"


def test_status_by_number_of_items():
    counts = _counts(entities([_record("x")], REFERENCES))
    assert counts["value"]["status"] == "INSUFFICIENT_DATA"  # 2 < MIN_ITEMS
    two_runs = [_record("x", repetition=r) for r in (1, 2)]
    counts = _counts(entities(two_runs, REFERENCES))
    assert counts["value"]["status"] == "VALID"  # 4 >= MIN_ITEMS


def test_conditions_are_aggregated_separately():
    noise = {"factor": "noise", "level": "stark", "params": {}}
    output = entities([_record("x"), _record("x", condition=noise)], REFERENCES)
    assert sorted(row["condition"] for row in output["aggregated"]) == [
        "noise/stark",
        "unmodified",
    ]


def test_load_references_rejects_duplicate_case_ids(tmp_path):
    metadata = {"dialogue_id": "d01", "turns": [{"turn_id": "t01"}]}
    first = tmp_path / "es.json"
    second = tmp_path / "et.json"
    first.write_text(json.dumps(metadata), encoding="utf-8")
    second.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="d01_t01"):
        load_references([first, second])


def test_load_references_accepts_byte_order_mark(tmp_path):
    path = tmp_path / "metadata.json"
    metadata = {"dialogue_id": "d01", "turns": [TURN]}
    path.write_text(json.dumps(metadata), encoding="utf-8-sig")
    assert list(load_references([path])) == ["d01_t03"]


def _is_dialogue_metadata(path):
    """True for readable dialogue metadata; other or broken JSON files are skipped."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and "dialogue_id" in data


@pytest.mark.skipif(
    "BENCHMARK_DATA_DIR" not in os.environ, reason="needs local metadata"
)
def test_reference_translation_finds_all_items():
    """Data check: every fact and term must be found in its own reference translation.

    Fails if accepted_target_variants do not match the reference_translation.
    """
    root = Path(os.environ["BENCHMARK_DATA_DIR"])
    paths = [p for p in root.rglob("*.json") if _is_dialogue_metadata(p)]
    problems = []
    for path in paths:
        references = load_references([path])
        records = [
            {
                "candidate": "reference",
                "case_id": case_id,
                "repetition": 1,
                "error": None,
                "condition": None,
                "result": {
                    "source_language": turn["source_language"],
                    "target_language": turn["target_language"],
                    "translated_transcript": turn["reference_translation"],
                },
            }
            for case_id, turn in references.items()
        ]
        for turn in entities(records, references)["per_turn"]:
            if turn.get("missed"):
                problems.append(
                    f"{path.name} {turn['case_id']}: missed {turn['missed']}"
                )
            if turn.get("false_positives"):
                problems.append(
                    f"{path.name} {turn['case_id']}: false positives {turn['false_positives']}"
                )
    assert not problems, "\n".join(problems)


# Matching on normalised text (rules in test_text_normalization.py)


def _single_fact_refs(expected, variants=(), target="de"):
    turn = {
        "turn_id": "t01",
        "source_language": "es",
        "target_language": target,
        "critical_information": [
            {
                "id": "t01_fact_01",
                "meaning": "x",
                "expected_value": expected,
                "accepted_target_variants": list(variants),
            }
        ],
        "terminology": [],
    }
    return {"d01_t01": turn}


def _found(expected, text, variants=(), target="de"):
    record = _record(text, case_id="d01_t01", target=target)
    output = entities([record], _single_fact_refs(expected, variants, target))
    return output["per_turn"][0]["missed"] == []


@pytest.mark.parametrize(
    "expected, text, target",
    [
        ("24,90 €", "die Rechnung über 24 Euro 90", "de"),
        ("24,90 €", "Die Rechnung über vierundzwanzig Euro neunzig.", "de"),
        (
            "01.11.2025",
            "Su contrato está vigente desde el 1 de noviembre de 2025.",
            "es",
        ),
        ("189,50 €", "yüz seksen dokuz avro elli", "tr"),
    ],
)
def test_normalised_values_are_found(expected, text, target):
    assert _found(expected, text, target=target)


def test_number_inside_longer_number_is_not_found():
    assert not _found("20", "im Jahr 2026")


def test_wrong_digit_is_not_found():
    assert not _found("583174", "die Nummer ist 583147")


@pytest.mark.parametrize(
    "expected, text, found",
    [
        ("01.11.", "am 1. November 2025", True),  # reference without year
        ("01.11.2025", "am 1. November", False),  # year missing
        ("01.11.2025", "am 1. November 2026", False),  # wrong year
    ],
)
def test_date_year_rule(expected, text, found):
    assert _found(expected, text) is found


@pytest.mark.parametrize(
    "target, method", [("de", "text2num"), ("tr", "num2words"), ("et", None)]
)
def test_number_word_method_per_language(target, method):
    output = entities(
        [_record("x", case_id="d01_t01", target=target)],
        _single_fact_refs("5", target=target),
    )
    assert output["aggregated"][0]["number_words"] == method


# Layer C: entity classes and precision


def _classes(output):
    return output["aggregated"][0]["classes"]


@pytest.mark.parametrize(
    "expected, entity_class",
    [
        ("24,90 €", "AMOUNT"),
        ("01.11.2025", "DATE"),
        ("DE00 4826 1937 0562 8419 73", "ACCOUNT_ID"),  # IBAN format
        ("583174", "NUMBER"),
        ("10:30", "TIME"),
        ("Laura Neumann", "TEXT"),
        ("746281 – falsch", "TEXT"),  # not one formatted value
    ],
)
def test_class_is_derived_from_format(expected, entity_class):
    output = entities([_record("x", case_id="d01_t01")], _single_fact_refs(expected))
    assert list(_classes(output)) == [entity_class]


def test_entity_class_from_metadata_overrides_format():
    references = _single_fact_refs("583174")
    references["d01_t01"]["critical_information"][0]["entity_class"] = "CONTRACT_ID"
    output = entities([_record("x", case_id="d01_t01")], references)
    assert list(_classes(output)) == ["CONTRACT_ID"]


def test_statements_and_terms_get_default_classes():
    classes = _classes(entities([_record("x")], REFERENCES))
    assert classes["STATEMENT"]["expected"] == 1
    assert classes["DOMAIN_TERM"]["expected"] == 1


def test_wrong_amount_is_false_positive():
    output = entities(
        [_record("Die Rechnung über 25,90 €", case_id="d01_t01")],
        _single_fact_refs("24,90 €"),
    )
    amount = _classes(output)["AMOUNT"]
    assert (amount["found"], amount["false_positives"], amount["precision"]) == (
        0,
        1,
        0.0,
    )
    assert output["per_turn"][0]["false_positives"] == ["2590 eur"]


def test_invented_number_is_false_positive():
    output = entities(
        [_record("Ihre Kundennummer ist 4711.", case_id="d01_t01")],
        _single_fact_refs("24,90 €"),
    )
    assert _classes(output)["NUMBER"]["false_positives"] == 1


def test_correct_value_has_full_precision():
    output = entities(
        [_record("Die Rechnung über 24,90 €", case_id="d01_t01")],
        _single_fact_refs("24,90 €"),
    )
    amount = _classes(output)["AMOUNT"]
    assert (amount["found"], amount["false_positives"], amount["precision"]) == (
        1,
        0,
        1.0,
    )


def test_value_from_reference_translation_is_no_false_positive():
    references = _single_fact_refs("24,90 €")
    references["d01_t01"]["reference_translation"] = "24,90 € für 12 Monate"
    output = entities([_record("24,90 € für 12 Monate", case_id="d01_t01")], references)
    assert output["per_turn"][0]["false_positives"] == []


def test_date_with_year_allowed_by_date_without_year():
    output = entities(
        [_record("am 1. November 2025", case_id="d01_t01")], _single_fact_refs("01.11.")
    )
    assert output["per_turn"][0]["false_positives"] == []


def test_precision_only_measured_for_formatted_classes():
    classes = _classes(entities([_record("Laura Neumann")], REFERENCES))
    assert classes["TEXT"]["precision_measured"] is False
    assert classes["TEXT"]["precision"] is None
    assert classes["NUMBER"]["precision_measured"] is True


def test_single_digits_are_not_counted():
    output = entities(
        [_record("in 5 Minuten", case_id="d01_t01")], _single_fact_refs("24,90 €")
    )
    assert output["per_turn"][0]["false_positives"] == []


# Layer D: F1 per class and macro critical entity F1


def _aggregated(output):
    return output["aggregated"][0]


def test_unknown_entity_class_is_rejected():
    references = _single_fact_refs("583174")
    references["d01_t01"]["critical_information"][0]["entity_class"] = (
        "CONTRACT_NUMBER"  # typo
    )
    with pytest.raises(ValueError, match="CONTRACT_NUMBER"):
        entities([_record("x", case_id="d01_t01")], references)


def test_false_positive_counts_against_expected_entity_class():
    references = _single_fact_refs("746218")
    references["d01_t01"]["critical_information"][0]["entity_class"] = "CONTRACT_ID"
    output = entities([_record("die Nummer ist 746281", case_id="d01_t01")], references)
    contract = _classes(output)["CONTRACT_ID"]
    assert (contract["found"], contract["false_positives"], contract["f1"]) == (
        0,
        1,
        0.0,
    )
    assert "NUMBER" not in _classes(output)


def test_f1_of_correct_value_is_one():
    output = entities(
        [_record("24,90 €", case_id="d01_t01")], _single_fact_refs("24,90 €")
    )
    assert _classes(output)["AMOUNT"]["f1"] == 1.0
    assert _aggregated(output)["macro_f1"] == 100.0


def test_f1_combines_recall_and_precision():
    # expected 24,90 € found, plus an invented amount: P = 1/2, R = 1, F1 = 2/3
    output = entities(
        [_record("24,90 € und 5,00 €", case_id="d01_t01")], _single_fact_refs("24,90 €")
    )
    assert _classes(output)["AMOUNT"]["f1"] == pytest.approx(2 / 3)


def test_class_with_only_false_positives_counts_as_zero():
    output = entities(
        [_record("24,90 €, Kundennummer 4711", case_id="d01_t01")],
        _single_fact_refs("24,90 €"),
    )
    assert _classes(output)["NUMBER"]["f1"] == 0.0
    assert _aggregated(output)["macro_f1"] == pytest.approx(
        50.0
    )  # AMOUNT 1.0, NUMBER 0.0


def test_recall_only_class_uses_recall_as_f1():
    classes = _classes(entities([_record("Laura Neumann")], REFERENCES))
    assert classes["TEXT"]["f1"] == classes["TEXT"]["recall"] == 1.0


def test_statements_do_not_count_in_macro_f1():
    output = entities([_record("nicht kündigen")], REFERENCES)
    assert "STATEMENT" not in _aggregated(output)["macro_f1_classes"]
    assert _classes(output)["STATEMENT"]["recall"] == 1.0


def test_macro_f1_marks_classes_with_little_data():
    output = entities(
        [_record("24,90 €", case_id="d01_t01")], _single_fact_refs("24,90 €")
    )
    row = _aggregated(output)
    assert row["low_data_classes"] == ["AMOUNT"]  # 1 < MIN_ITEMS
    assert row["macro_f1_status"] == "INSUFFICIENT_DATA"


def test_macro_f1_is_none_without_entities():
    output = entities([_record("x", error="TIMEOUT")], REFERENCES)
    row = _aggregated(output)
    assert (row["macro_f1"], row["macro_f1_status"]) == (None, "N/A")


# Review fixes: separate numbers, amounts in cents, grouped numbers


def test_separate_numbers_are_not_joined():
    text = "Laura Neumann, Vertragsnummer 583174, 12 Monate"
    output = entities([_record(text)], REFERENCES)
    assert "t03_fact_02" not in output["per_turn"][0]["missed"]
    assert output["per_turn"][0]["false_positives"] == ["12"]


@pytest.mark.parametrize(
    "expected, text",
    [
        ("25,00 €", "25 Euro"),
        ("25 €", "25,00 €"),
        ("189,50 €", "189,5 €"),
        ("24,90 €", "€24.90"),
        ("1.000 €", "1000 Euro"),
    ],
)
def test_amounts_with_and_without_cents_match(expected, text):
    assert _found(expected, text)


def test_number_read_in_groups_is_found_without_false_positives():
    output = entities([_record("Laura Neumann, 58 31 74")], REFERENCES)
    assert "t03_fact_02" not in output["per_turn"][0]["missed"]
    assert output["per_turn"][0]["false_positives"] == []


def test_false_positive_counts_against_missed_class():
    turn = {
        "turn_id": "t01",
        "source_language": "es",
        "target_language": "de",
        "reference_translation": "Vertrag 583174, Kunde 991122.",
        "critical_information": [
            {
                "id": "t01_fact_01",
                "meaning": "contract",
                "expected_value": "583174",
                "entity_class": "CONTRACT_ID",
            },
            {
                "id": "t01_fact_02",
                "meaning": "customer",
                "expected_value": "991122",
                "entity_class": "CUSTOMER_ID",
            },
        ],
        "terminology": [],
    }
    record = _record("Vertrag 583174, Kunde 991133.", case_id="d01_t01")
    classes = entities([record], {"d01_t01": turn})["aggregated"][0]["classes"]
    assert classes["CUSTOMER_ID"]["false_positives"] == 1
    assert classes["CONTRACT_ID"]["false_positives"] == 0
