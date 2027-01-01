"""
Technical reliability of a candidate.

purpose: measure how often a candidate succeeds on the first attempt
(first-attempt valid success rate, scoring specification chapter 8).

used by:
- performance_checks/evaluate_run.py

uses:
- RunRecord fields status, failure_category, attempts and retry_errors
"""


def reliability(records: list[dict], references: dict[str, dict]) -> dict:
    """Return the first-attempt valid success rate (0-100).

    Evaluates one candidate and one condition per call.

    Rate = successful first attempts / eligible first attempts * 100.
    - Not eligible: UNSUPPORTED and our own errors (BENCHMARK_ERROR,
      EVALUATION_ERROR). They are counted but not scored.
    - status describes the last attempt. If attempts > 1, the first attempt
      failed, even if the final status is SUCCESS.
    - A run without output audio is a failure (EMPTY_OUTPUT).

    Averaged per test case, then language direction, then language pair, so a
    case with many repetitions does not dominate. The direction comes from the
    dialogue metadata, because failed runs have no result.

    Diagnostics (not scored): retry rate, final success after retry, and
    timeout, connection drop and empty output rate.
    """
    raise NotImplementedError
