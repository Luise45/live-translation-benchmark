"""Reliability check: First-attempt Valid Success Rate.
Purpose: measure how reliably a candidate runs through technically.
Used by: score.py
Uses: status and error type of each run in results.jsonl.
"""

from collections import Counter
from .latency import aggregate_latency_scores

# only these two statuses say something about the candidate
ELIGIBLE_STATUSES = {"SUCCESS", "FAILED"}
# our own errors and unsupported languages are not counted
EXCLUDED_STATUSES = {"UNSUPPORTED", "BENCHMARK_ERROR", "EVALUATION_ERROR"}

def _direction(source: object, target: object) -> tuple[str, str] | None:
    # return (source, target) only if both are non-empty strings
    if all(isinstance(lang, str) and lang for lang in (source, target)):
        return (source, target)
    return None

 # no data must stay None, never 0
def _percent(part: int, total: int) -> float | None:
    return 100.0 * part / total if total else None

def reliability(records: list[dict], references: dict[str, dict]) -> dict:
    """Return the share of eligible first attempts that succeeded.

    Rules from the scoring specification, section 8:
    - Formula: successful first attempts / eligible first attempts.
    - Counts as failure: TIMEOUT, CONNECTION_DROP, EMPTY_OUTPUT, INVALID_OUTPUT, PROVIDER_ERROR, provider service unavailable.
    - Not automatically a provider failure: UNSUPPORTED, wrong benchmark API key, errors of our evaluation ASR or runner, BENCHMARK_ERROR.
    - Aggregate per test case first, so that cases with many repetitions do not dominate.
    """
 # evaluate one candidate and condition
    if records and any(
        record.get("candidate") != records[0].get("candidate")
        or record.get("condition") != records[0].get("condition")
        for record in records
    ):
        raise ValueError("Evaluate each candidate and condition separately.")

    outcomes: dict[str, list[float]] = {}  
    directions: dict[str, set[tuple[str, str]]] = {} 
    unsupported_cases: set[str] = set()
    statuses: Counter = Counter()
    failure_categories: Counter = Counter()
    eligible = successes = retried = retried_success = invalid = 0

    for record in records:
        case_id = record.get("case_id")
        status = record.get("status")
        attempts = record.get("attempts")
    raise NotImplementedError("reliability check not implemented yet")