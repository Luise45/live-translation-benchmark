import pytest

from app.benchmark.performance_checks.latency import (
    aggregate_latency_scores,
    latency,
    normalize_ttfa,
)


@pytest.mark.parametrize(
    ("ttfa_ms", "expected"),
    [
        (1000, 100),
        (2000, 100),
        (2750, 75),
        (5000, 0),
        (6000, 0),
    ],
)
def test_normalize_ttfa(ttfa_ms, expected):
    assert normalize_ttfa(ttfa_ms) == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    [None, -1, float("nan"), float("inf"), True, "2500"],
)
def test_invalid_ttfa_is_not_a_score(value):
    with pytest.raises(ValueError):
        normalize_ttfa(value)


def test_anchors_can_be_configured():
    assert normalize_ttfa(
        3000,
        good_anchor_ms=1000,
        bad_anchor_ms=5000,
    ) == pytest.approx(50)


@pytest.mark.parametrize(
    ("good_anchor_ms", "bad_anchor_ms"),
    [
        (5000, 2000),
        (2000, 2000),
        (-1000, 5000),
    ],
)
def test_invalid_anchors_are_rejected(good_anchor_ms, bad_anchor_ms):
    with pytest.raises(ValueError):
        normalize_ttfa(
            3000,
            good_anchor_ms=good_anchor_ms,
            bad_anchor_ms=bad_anchor_ms,
        )


def test_repetitions_do_not_increase_case_weight():
    case_scores = {
        ("case_1", "de", "en"): [100, 100, 100],
        ("case_2", "de", "en"): [0],
    }

    assert aggregate_latency_scores(case_scores) == pytest.approx(50)


def test_language_directions_have_equal_weight():
    case_scores = {
        ("case_1", "de", "en"): [100],
        ("case_2", "de", "en"): [100],
        ("case_3", "en", "de"): [0],
    }

    assert aggregate_latency_scores(case_scores) == pytest.approx(50)


def test_language_pairs_have_equal_weight():
    case_scores = {
        ("case_1", "de", "en"): [100],
        ("case_2", "en", "de"): [100],
        ("case_3", "de", "es"): [0],
    }

    assert aggregate_latency_scores(case_scores) == pytest.approx(50)


def test_empty_case_scores():
    assert aggregate_latency_scores({}) is None


def make_record(
    case_id,
    ttfa_ms,
    *,
    source="de",
    target="en",
    candidate="test",
    repetition=1,
):
    return {
        "candidate": candidate,
        "case_id": case_id,
        "repetition": repetition,
        "result": {
            "source_language": source,
            "target_language": target,
            "time_to_first_audio_ms": ttfa_ms,
        },
        "error": None,
        "audio_file": "audio/test.wav",
    }


def test_normalization_happens_before_aggregation():
    records = [
        make_record("case_1", 1000, repetition=1),
        make_record("case_1", 5000, repetition=2),
    ]

    result = latency(records, {})

    assert result["conversational_latency"] == pytest.approx(50)
    assert result["status"] == "VALID"
    assert result["valid_measurements"] == 2


def test_failed_and_invalid_measurements_are_excluded():
    failed = make_record("case_1", None, repetition=4)
    failed["error"] = "Timeout"
    failed["result"] = None

    empty = make_record("case_1", 2000, repetition=5)
    empty["audio_file"] = None

    records = [
        make_record("case_1", 2750, repetition=1),
        make_record("case_1", None, repetition=2),
        make_record("case_1", -1, repetition=3),
        failed,
        empty,
    ]

    result = latency(records, {})

    assert result["conversational_latency"] == pytest.approx(75)
    assert result["status"] == "VALID"
    assert result["valid_measurements"] == 1
    assert result["failed_runs"] == 2
    assert result["missing_measurements"] == 1
    assert result["invalid_measurements"] == 1


def test_case_without_valid_measurement_blocks_score():
    records = [
        make_record("case_1", 2000),
        make_record("case_2", None),
    ]

    result = latency(records, {})

    assert result["conversational_latency"] is None
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["cases_without_valid_ttfa"] == ["case_2"]


def test_zero_is_a_valid_latency_score():
    result = latency([make_record("case_1", 6000)], {})

    assert result["conversational_latency"] == 0
    assert result["status"] == "VALID"
    assert result["valid_measurements"] == 1


def test_empty_records_are_not_computable():
    result = latency([], {})

    assert result["conversational_latency"] is None
    assert result["status"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("field", ["candidate", "condition"])
def test_different_evaluation_groups_are_rejected(field):
    first = make_record("case_1", 2000)
    second = make_record("case_1", 3000, repetition=2)
    second[field] = "different"

    with pytest.raises(ValueError, match="separately"):
        latency([first, second], {})


def test_conflicting_language_directions_are_detected():
    records = [
        make_record("case_1", 2000, source="de", target="en"),
        make_record(
            "case_1",
            3000,
            source="en",
            target="de",
            repetition=2,
        ),
    ]

    result = latency(records, {})

    assert result["conversational_latency"] is None
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["cases_with_conflicting_directions"] == ["case_1"]


def test_missing_case_id_blocks_score():
    records = [
        make_record("case_1", 2000),
        make_record(None, 3000),
    ]

    result = latency(records, {})

    assert result["conversational_latency"] is None
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["invalid_measurements"] == 1
