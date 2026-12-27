"""Reliability check: First-attempt Valid Success Rate.
Purpose: measure how reliably a candidate runs through technically.
Used by: score.py
Uses: status and error type of each run in results.jsonl.
"""


def reliability(records: list[dict]) -> dict:
    """Return the share of eligible first attempts that succeeded.

    Rules from the scoring specification, section 8:
    - Formula: successful first attempts / eligible first attempts.
    - Counts as failure: TIMEOUT, CONNECTION_DROP, EMPTY_OUTPUT,
      INVALID_OUTPUT, PROVIDER_ERROR, provider service unavailable.
    - Not automatically a provider failure: UNSUPPORTED, wrong benchmark
      API key, errors of our evaluation ASR or runner, BENCHMARK_ERROR.
    - Aggregate per test case first, so that cases with many repetitions
      do not dominate.
    """
    raise NotImplementedError("reliability check not implemented yet")