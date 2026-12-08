"""
Latency metrics from saved benchmark results.

purpose: median and p95 of time to first audio and completion lag.

used by:
- performance_checks/score.py

does not contain:
- runner_wall_time_ms or total_processing_time_ms: they include real-time
  sending and setup and are not comparable between candidates
"""


def latency(records: list[dict], references: dict[str, dict]) -> dict:
    """Return median and p95 of time_to_first_audio_ms and completion_lag_ms.

    Comparison endpoint is the first received audio chunk for all candidates.
    Failed runs are excluded from the values but counted.
    """
    raise NotImplementedError
