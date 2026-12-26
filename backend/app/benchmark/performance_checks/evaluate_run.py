"""read saved benchmark records and register performance checks

- runner writes results.jsonl
- Loading records does not run providers or calculate scores
"""

import argparse
import json
from collections import defaultdict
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
from app.benchmark.scoring import CORE_CRITERIA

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
    # "negation": not checked yet, planned as part of COMET (XY-294)
    # "terminology": part of entities() (class DOMAIN_TERM)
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
        metadata = json.loads(Path(path).read_text(encoding="utf-8-sig"))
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


def _condition_key(condition: dict | None) -> str:
    """Group identical conditions regardless of JSON key order."""
    return json.dumps(condition, sort_keys=True)


def _expected_cases(run_dir: Path) -> dict[str, set[str]]:
    """Read the planned turns for each condition from the saved run."""
    cases = json.loads((run_dir / "cases.json").read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases.json must contain a non-empty list of cases.")

    level_path = run_dir / "level.json"
    level = {}
    if level_path.exists():
        level = json.loads(level_path.read_text(encoding="utf-8"))
        if not isinstance(level, dict):
            raise ValueError("level.json must contain a JSON object.")

    conditions = level.get("conditions", [])
    degrade_speakers = level.get("degrade_speakers", ["client"])
    expected = defaultdict(set)
    seen = set()

    for case in cases:
        case_id = case.get("id") if isinstance(case, dict) else None
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError("cases.json requires unique, non-empty case IDs.")
        seen.add(case_id)

        # runner sends affected turns only under the configured conditions
        speaker = case.get("tags", {}).get("speaker")
        planned = conditions if speaker in degrade_speakers else []
        for condition in planned or [None]:
            expected[_condition_key(condition)].add(case_id)

    return dict(expected)


def score_run(run_dir: Path, checks: list[str], metadata_paths: list[Path]) -> dict:
    """Evaluate latency per candidate and condition without calculating an overall score."""
    unknown = sorted(set(checks) - CHECKS.keys())
    if unknown:
        raise ValueError(f"Unknown checks: {unknown}")
    if checks != ["latency"]:
        raise ValueError("Only checks=['latency'] is supported in this version.")

    # TTFA does not require the reference translations in metadata_paths
    records = load_results(run_dir)
    expected = _expected_cases(run_dir)
    groups: dict[str, dict[str, list[dict]]] = {}

    for record in records:
        key = _condition_key(record.get("condition"))
        if key not in expected:
            raise ValueError(f"Unexpected condition {key}; check level.json.")
        candidate_groups = groups.setdefault(record["candidate"], {})
        candidate_groups.setdefault(key, []).append(record)

    results = {}
    for candidate, candidate_groups in sorted(groups.items()):
        conditions = []
        for key, expected_ids in expected.items():
            group = candidate_groups.get(key, [])
            observed = {
                record["case_id"]
                for record in group
                if isinstance(record.get("case_id"), str) and record["case_id"].strip()
            }
            if observed - expected_ids:
                raise ValueError(f"{candidate}: unexpected case for condition {key}")

            # latency check cannot detect a turn with no record at all
            missing = sorted(expected_ids - observed)
            metrics = CHECKS["latency"](group, {})
            if missing:
                metrics["conversational_latency"] = None
                metrics["status"] = "INSUFFICIENT_DATA"

            conditions.append(
                {
                    "condition": json.loads(key),
                    "missing_case_ids": missing,
                    "latency": metrics,
                }
            )

        missing_criteria = list(CORE_CRITERIA)
        if all(item["latency"]["status"] == "VALID" for item in conditions):
            missing_criteria.remove("conversational_latency")

        results[candidate] = {
            "conditions": conditions,
            "overall_score": None,
            "missing_criteria": missing_criteria,
        }

    return {"candidates": results}


def main() -> None:
    """Print the latency report as JSON without modifying the saved run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Run folder containing results.jsonl and cases.json.",
    )
    args = parser.parse_args()

    try:
        report = score_run(args.run_dir, checks=["latency"], metadata_paths=[])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
