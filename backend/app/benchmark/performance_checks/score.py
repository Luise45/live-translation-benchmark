"""
Entry point for performance checks.

purpose: read a saved results folder plus reference metadata, run the selected
checks and write scores.json and scores.csv into the run folder.

used by:
- benchmark/runner.py (after a run)
- command line, on an existing results folder:
  python -m app.benchmark.performance_checks.score results/<run>

uses:
- performance_checks/latency.py, stability.py, translation_quality.py, transcription_quality.py, content.py

does not contain:
- running candidates
"""

import json
from collections.abc import Callable
from pathlib import Path

from app.benchmark.performance_checks.content import entities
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
    # "negation": negation, - need to be imported from not content
    # "terminology": terminology,  - need to be imported from not content
}


def load_results(run_dir: Path) -> list[dict]:
    """Read results.jsonl from a run folder."""
    raise NotImplementedError


def load_references(metadata_paths: list[Path]) -> dict[str, dict]:
    """Read reference data per case id from the dialogue metadata files.

    Key convention: "<dialogue_id>_<turn_id>", e.g. "d01_t03". It must match
    RunRecord.case_id written by the runner. Value: the turn dict from the
    metadata file, unchanged.

    Raises ValueError if two files produce the same key (e.g. the same dialogue
    in two languages or variants loaded together), so references are never
    silently overwritten.
    """
    references: dict[str, dict] = {}
    sources: dict[str, Path] = {}
    for path in metadata_paths:
        metadata = json.loads(Path(path).read_text(encoding="utf-8"))
        dialogue_id = metadata["dialogue_id"]
        for turn in metadata["turns"]:
            case_id = f"{dialogue_id}_{turn['turn_id']}"
            if case_id in references:
                raise ValueError(
                    f"duplicate case id {case_id!r} in {path} and {sources[case_id]}"
                )
            references[case_id] = turn
            sources[case_id] = path
    return references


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
