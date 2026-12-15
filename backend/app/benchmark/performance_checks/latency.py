
from math import isfinite
from statistics import mean


DEFAULT_GOOD_ANCHOR_MS = 2000.0
DEFAULT_BAD_ANCHOR_MS = 5000.0


def _is_valid_time(value: object) -> bool:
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
    if not _is_valid_time(ttfa_ms):
        raise ValueError("TTFA must be a finite, non-negative number.")

    if not (
        _is_valid_time(good_anchor_ms)
        and _is_valid_time(bad_anchor_ms)
        and good_anchor_ms < bad_anchor_ms
    ):
        raise ValueError("Invalid TTFA anchors.")

    score = 100.0 * (bad_anchor_ms - ttfa_ms) / (
        bad_anchor_ms - good_anchor_ms
    )

    return max(0.0, min(100.0, score))


def aggregate_latency_scores(
    case_scores: dict[tuple[str, str, str], list[float]],
) -> float | None:
    # aggregate scores across the benchmark
    # order: repetition --> test case --> language direction --> language pair --> criterion score
    if not case_scores:
        return None

    direction_scores: dict[tuple[str, str], list[float]] = {}

    # first calculate the mean score of all valid repetitions for eacht test case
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


def latency(records: list[dict], references: dict[str, dict]) -> dict:
    raise NotImplementedError
