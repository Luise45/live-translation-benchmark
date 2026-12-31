# Unit tests for the reliability check, using small fake records
import pytest
from app.benchmark.performance_checks.reliability import reliability

REFS = {"a": {"source_language": "de", "target_language": "en"}}

# build one fake results.jsonl record
def run(status="SUCCESS", attempts=1, case="a", **extra):
    ok = status == "SUCCESS"
    record = {
        "candidate": "mock",
        "condition": None,
        "case_id": case,
        "status": status,
        "attempts": attempts,
        "audio_file": "x.wav" if ok else None,
        "result": {"source_language": "de", "target_language": "en"} if ok else None,
    }
    return record | extra

