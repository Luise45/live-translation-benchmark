"""
Stability across repetitions.

purpose: how much results vary when the same case runs several times.

used by:
- performance_checks/score.py
"""


def stability(records: list[dict], references: dict[str, dict]) -> dict:
    """Return the spread of latency and the variation of output text per case."""
    raise NotImplementedError
