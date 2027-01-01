# Manual check: score WER on an existing run folder (results.jsonl + metadata).
# uv run python -m app.benchmark.performance_checks.check_wer results/<timestamp> ../testdata/audio-en/d1_metadata.json
import argparse
import json
from collections import defaultdict
from pathlib import Path

from app.benchmark.performance_checks.transcription_quality import normalise, wer


def build_references(paths: list[str]) -> dict[str, dict]:
    # Build {case_id: turn} from metadata files; case_id = dialogue_id + "_" + turn_id.
    references: dict[str, dict] = {}
    for path in paths:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
        for turn in meta["turns"]:
            case_id = f"{meta['dialogue_id']}_{turn['turn_id']}"
            if case_id in references:
                raise ValueError(f"Duplicate case_id {case_id} in {path}")
            references[case_id] = turn
    return references


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument(
        "metadata",
        nargs="+",
        help="one or more <dialogue>_metadata.json files (reference transcripts)",
    )
    ap.add_argument(
        "--show",
        type=int,
        default=3,
        help="print this many reference/hypothesis pairs for eyeballing",
    )
    args = ap.parse_args()

    # One JSON object per line = one candidate x case x repetition (x condition).
    lines = (
        (Path(args.run_dir) / "results.jsonl").read_text(encoding="utf-8").splitlines()
    )
    records = [json.loads(line) for line in lines if line.strip()]

    references = build_references(args.metadata)

    # Group like score_run will: per candidate and condition.
    groups = defaultdict(list)
    for r in records:
        groups[(r["candidate"], str(r.get("condition")))].append(r)

    for (candidate, condition), recs in sorted(groups.items()):
        res = wer(recs, references)
        shown = "n/a" if res["wer"] is None else f"{res['wer']:.1%}"
        
        print(
            f"{candidate:15} {condition:25} WER={shown:>7} {res['status']} "
            f"valid={res['valid_measurements']} failed={res['failed_runs']} "
            f"missing={res['missing_measurements']} no_ref={res['missing_references']}"
        )
      
        # Show each direction so a failing one isn't hidden by the overall result
        for direction, stats in sorted(res["by_direction"].items()):
            # wer is None when the direction has insufficient data
            wer_text = "n/a" if stats["wer"] is None else f"{stats['wer']:.1%}"
            print(
                f"    {direction}: WER={wer_text} {stats['status']} "
                f"valid={stats['valid_measurements']} "
                f"no_transcript={stats['cases_without_valid_transcript']}"
            )
    for r in records[: args.show]:
        turn = references.get(r["case_id"], {})
        ref = turn.get("source_transcript")
        hyp = (r.get("result") or {}).get("source_transcript")
        # Use the reference language so number words are converted like in wer()
        lang = turn.get("source_language")
        print(f"\n[{r['candidate']} {r['case_id']}]")
        print("  REF:", normalise(ref, lang) if ref else None)
        print("  HYP:", normalise(hyp, lang) if hyp else None)


if __name__ == "__main__":
    main()
