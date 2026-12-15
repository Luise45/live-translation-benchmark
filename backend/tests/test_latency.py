import pytest

from app.benchmark.performance_checks.latency import (
    aggregate_latency_scores,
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
