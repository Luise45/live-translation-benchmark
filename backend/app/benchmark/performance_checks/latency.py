
from math import isfinite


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


def latency(records: list[dict], references: dict[str, dict]) -> dict:
    raise NotImplementedError
