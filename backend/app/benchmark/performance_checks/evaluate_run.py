"""read saved benchmark records and register performance checks

- runner writes results.jsonl
- Loading records does not run providers or calculate scores
"""

import json
from collections.abc import Callable
from pathlib import Path

from app.benchmark.performance_checks.content import entities, negation, terminology
from app.benchmark.performance_checks.latency import latency
from app.benchmark.performance_checks.stability import stability
from app.benchmark.performance_checks.transcription_quality import wer
from app.benchmark.performance_checks.translation_quality import (
    chrf,
    comet,
    cometkiwi,
    xcomet,
)

# All checks share this signature: (records, references) -> results
Check = Callable[[list[dict], dict[str, dict]], dict]

# Lookup table: check name in levels.yaml -> function
CHECKS: dict[str, Check] = {
    "latency": latency,
    "stability": stability,
    "chrf": chrf,
    "comet": comet,
    "xcomet": xcomet,
    "cometkiwi": cometkiwi,
    "wer": wer,
    "entities": entities,
    "negation": negation,
    "terminology": terminology,
}


def load_results(run_dir: Path) -> list[dict]:
    """read all runner records, including failed attempts, in file order"""
    path = run_dir / "results.jsonl"
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc

            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")

            candidate = record.get("candidate")
            if not isinstance(candidate, str) or not candidate.strip():
                raise ValueError(f"{path}:{line_number}: missing candidate")

            records.append(record)

    if not records:
        raise ValueError(f"{path}: no benchmark records")

    return records


def load_references(metadata_paths: list[Path]) -> dict[str, dict]:
    """Read reference data per case id from the dialogue metadata files."""
    raise NotImplementedError


def score_run(run_dir: Path, checks: list[str], metadata_paths: list[Path]) -> dict:
    """Run the selected checks, group by candidate and condition, write scores.json and scores.csv.

    Raises ValueError for an unknown check name.
    """
    raise NotImplementedError


def main() -> None:
    """Command line: score an existing results folder."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
