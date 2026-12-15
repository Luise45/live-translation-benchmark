
# Evaluate conversational latency

from math import isfinite
from statistics import mean


# preliminary scoring thresholds from metrics pdf
# TTFA of 2 seconds or less receives 100 points
# TTFA of 5 seconds or more receives 0 points
DEFAULT_GOOD_ANCHOR_MS = 2000.0
DEFAULT_BAD_ANCHOR_MS = 5000.0


def _is_valid_time(value: object) -> bool:
    # reject missing values, strings, booleans, negative numbers,
    # infinity and NaN (Not a Number) to prevent invalid scores
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and value >= 0
    )


def normalize_ttfa(
    ttfa_ms: float,
    *,
    good_anchor_ms: float = DEFAULT_GOOD_ANCHOR_MS,
    bad_anchor_ms: float = DEFAULT_BAD_ANCHOR_MS,
) -> float:
    # convert TTFA in milliseconds to a score between 0 and 100
    if not _is_valid_time(ttfa_ms):
        raise ValueError("TTFA must be a finite, non-negative number.")

    # ensure that the anchors are valid
    # also prevents division by zero
    if not (
        _is_valid_time(good_anchor_ms)
        and _is_valid_time(bad_anchor_ms)
        and good_anchor_ms < bad_anchor_ms
    ):
        raise ValueError("Invalid TTFA anchors.")

    # linear normalization
    score = 100.0 * (bad_anchor_ms - ttfa_ms) / (
        bad_anchor_ms - good_anchor_ms
    )

    # keep the score between 0 and 100
    # measurements outside the anchor range remain valid
    return max(0.0, min(100.0, score))


def aggregate_latency_scores(
    case_scores: dict[tuple[str, str, str], list[float]],
) -> float | None:
    # aggregate scores across the benchmark
    # order: repetition --> test case --> language direction --> language pair --> criterion score
    if not case_scores:
        return None

    direction_scores: dict[tuple[str, str], list[float]] = {}

    # first calculate the mean score of all valid repetitions for each test case
    # then group resulting scores by language direction
    for (_, source, target), repetition_scores in case_scores.items():
        direction_scores.setdefault((source, target), []).append(
            mean(repetition_scores)
        )

    pair_scores: dict[tuple[str, ...], list[float]] = {}

    # then calculate mean score for each language direction and group by language pair
    for direction, scores in direction_scores.items():
        pair = tuple(sorted(direction))
        pair_scores.setdefault(pair, []).append(mean(scores))

    # give every pair equal weight
    return mean(mean(scores) for scores in pair_scores.values())


def latency(
    records: list[dict],
    references: dict[str, dict],
    *,
    good_anchor_ms: float = DEFAULT_GOOD_ANCHOR_MS,
    bad_anchor_ms: float = DEFAULT_BAD_ANCHOR_MS,
) -> dict:
    # evaluate one candidate and condition; translation references are not needed
    # diagnostics will be added later

    # validate configuration even when no measurements are available
    normalize_ttfa(
        0.0,
        good_anchor_ms=good_anchor_ms,
        bad_anchor_ms=bad_anchor_ms,
    )

    if records and any(
        record.get("candidate") != records[0].get("candidate")
        or record.get("condition") != records[0].get("condition")
        for record in records
    ):
        raise ValueError("Evaluate each candidate and condition separately.")

    # store normalized repetition scores
    case_scores: dict[tuple[str, str, str], list[float]] = {}

    # track cases with at least one valid measurement
    observed_cases: set[str] = set()
    valid_cases: set[str] = set()

    # track language directions to detect inconsistent metadata
    case_directions: dict[str, tuple[str, str]] = {}
    conflicting_cases: set[str] = set()

    # missing measurement must not be interpreted as a score of zero
    valid = failed = missing = invalid = 0
    unidentified_case = False

    for record in records:
        case_id = record.get("case_id")

        # case id is required to group repeated executions
        if not isinstance(case_id, str) or not case_id:
            invalid += 1
            unidentified_case = True
            continue

        observed_cases.add(case_id)

        result = record.get("result")

        # failed candidate executions are excluded from score
        if record.get("error") is not None or result is None:
            failed += 1
            continue

        if not isinstance(result, dict):
            invalid += 1
            continue

        # runner stores output audio separately, not inside the result dictionary
        # audio_file contains the relative file path
        if not record.get("audio_file"):
            failed += 1
            continue

        # use existing TTFA measurement in milliseconds
        ttfa_ms = result.get("time_to_first_audio_ms")

        if ttfa_ms is None:
            missing += 1
            continue

        if not _is_valid_time(ttfa_ms):
            invalid += 1
            continue

        # language information is required for hierarchical aggregation
        source = result.get("source_language")
        target = result.get("target_language")

        if not all(
            isinstance(lang, str) and lang
            for lang in (source, target)
        ):
            invalid += 1
            continue

        direction = (source, target)

        # repeated executions of same test case must use same source and target language
        if (
            case_id in case_directions
            and case_directions[case_id] != direction
        ):
            conflicting_cases.add(case_id)

        case_directions[case_id] = direction

        # normalize each valid TTFA measurement before aggregation
        score = normalize_ttfa(
            ttfa_ms,
            good_anchor_ms=good_anchor_ms,
            bad_anchor_ms=bad_anchor_ms,
        )

        case_scores.setdefault(
            (case_id, source, target), []
        ).append(score)

        valid_cases.add(case_id)
        valid += 1

    # identify test cases without any valid TTFA measurement
    missing_cases = sorted(observed_cases - valid_cases)

    # check whether every observed test case has a valid TTFA measurement
    # full benchmark coverage is checked separately
    complete = bool(valid_cases) and not (
        missing_cases or conflicting_cases or unidentified_case
    )

    # return unweighted criterion score
    return {
        "conversational_latency": (
            aggregate_latency_scores(case_scores)
            if complete
            else None
        ),
        "status": "VALID" if complete else "INSUFFICIENT_DATA",
        "valid_measurements": valid,
        "failed_runs": failed,
        "missing_measurements": missing,
        "invalid_measurements": invalid,
        "cases_without_valid_ttfa": missing_cases,
        "cases_with_conflicting_directions": sorted(conflicting_cases),
    }
