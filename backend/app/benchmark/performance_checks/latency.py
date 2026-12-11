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

    Comparison endpoint for time_to_first_audio_ms is the first audible audio
    chunk (peak above SILENCE_PEAK), not the first received one, for all candidates.
    completion_lag_ms is not a top-level field: for OpenAI it is in
    metadata.latency; read it per candidate.
    Failed runs are excluded from the values but counted.
    """
    raise NotImplementedError
