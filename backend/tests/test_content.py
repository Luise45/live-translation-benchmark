"""Unit tests for performance_checks/content.py (layer A: recall)."""

import json
import os
from pathlib import Path

import pytest

from app.benchmark.performance_checks.content import entities
from app.benchmark.performance_checks.score import load_references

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
    output = entities([_record("")], REFERENCES)
    assert output["aggregated"][0]["turns_no_text"] == 1
    assert output["per_turn"][0]["status"] == "N/A"


def test_unknown_case_id_is_missing():
    output = entities([_record("x", case_id="d99_t01")], REFERENCES)
    assert output["aggregated"][0]["turns_missing_reference"] == 1
    assert output["per_turn"][0]["status"] == "MISSING"


def test_status_by_number_of_items():
    counts = _counts(entities([_record("x")], REFERENCES))
    assert counts["value"]["status"] == "INSUFFICIENT_DATA"  # 2 < MIN_ITEMS
    three_runs = [_record("x", repetition=r) for r in (1, 2)]
    counts = _counts(entities(three_runs, REFERENCES))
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


@pytest.mark.skipif(
    "BENCHMARK_DATA_DIR" not in os.environ, reason="needs local metadata"
)
def test_reference_translation_finds_all_items():
    """Data check: every fact and term must be found in its own reference translation.

    Fails if accepted_target_variants do not match the reference_translation.
    """
    root = Path(os.environ["BENCHMARK_DATA_DIR"])
    paths = [
        p
        for p in root.rglob("*.json")
        if "dialogue_id" in json.loads(p.read_text(encoding="utf-8"))
    ]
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
                problems.append(f"{path.name} {turn['case_id']}: {turn['missed']}")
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
