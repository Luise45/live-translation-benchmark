"""Summarize one runner output directory per candidate and translation direction."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def _p95(values: list[float]) -> float:
    """95th percentile with linear interpolation between the measured values."""
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=20, method="inclusive")[18]


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p95": None}
    return {"median": median(values), "p95": _p95(values)}


def summarize(run_dir: Path) -> list[dict]:
    """Group results.jsonl by candidate, source and target language using cases.json."""
    run_dir = Path(run_dir)
    cases = {
        case["id"]: case
        for case in json.loads((run_dir / "cases.json").read_text(encoding="utf-8"))
    }
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    with (run_dir / "results.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            case = cases[record["case_id"]]
            key = (
                record["candidate"],
                case["source_language"],
                case["target_language"],
            )
            groups[key].append({"record": record, "case": case})

    summary = []
    for (candidate, source, target), items in sorted(groups.items()):
        results = [
            item["record"]["result"]
            for item in items
            if item["record"]["result"] is not None
        ]
        speakers = sorted(
            {item["case"].get("tags", {}).get("speaker", "") for item in items} - {""}
        )
        summary.append(
            {
                "candidate": candidate,
                "direction": f"{source}->{target}",
                "speakers": speakers,
                "runs": len(items),
                "failed": sum(1 for item in items if item["record"]["error"]),
                "time_to_first_audio_ms": _stats(
                    [
                        r["time_to_first_audio_ms"]
                        for r in results
                        if r.get("time_to_first_audio_ms") is not None
                    ]
                ),
                "total_processing_time_ms": _stats(
                    [
                        r["total_processing_time_ms"]
                        for r in results
                        if r.get("total_processing_time_ms") is not None
                    ]
                ),
                "skipped_segments": sum(
                    len(r.get("metadata", {}).get("skipped_segments", []))
                    for r in results
                ),
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize a benchmark run per translation direction"
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Runner output directory with results.jsonl and cases.json",
    )
    args = parser.parse_args()
    summary = summarize(args.run_dir)
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for row in summary:
        ttfa = row["time_to_first_audio_ms"]
        print(
            f"{row['candidate']} | {row['direction']} | {', '.join(row['speakers'])} | "
            f"runs {row['runs']}, failed {row['failed']} | "
            f"TTFA median {ttfa['median']} ms, p95 {ttfa['p95']} ms"
        )


if __name__ == "__main__":
    main()
