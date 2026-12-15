"""Run configured benchmark cases and persist results; provider logic stays in candidates."""

import argparse
import importlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.core.interfaces import Candidate
from app.core.models import BenchmarkCase, BenchmarkConfig, RunRecord

# Candidate modules are imported only when a candidate is loaded.
CANDIDATES: dict[str, tuple[str, str]] = {
    "mock_s2s": (
        "app.candidates.c_mock",
        "MockCandidate",
    ),  # Offline candidate without API tokens.
    "openai_s2s": ("app.candidates.c_openai", "OpenAICandidate"),
    "cascade_deepgram_deepl_elevenlabs": (
        "app.candidates.c_deepgram_deepl_elevenlabs",
        "DeepgramDeepLElevenLabsCascadeCandidate",
    ),
    "azure_live_interpreter": (
        "app.candidates.c_azure_live_interpreter",
        "AzureLiveInterpreterCandidate",
    ),
    "gemini_s2s": ("app.candidates.c_gemini", "GeminiCandidate"),
    "gemini_4_live_translate": ("app.candidates.c_gemini_4", "Gemini4Candidate"),
    "cascade_google": ("app.candidates.c_cascade_google", "CascadeCandidate"),
    # "soniox": ("app.candidates.c_soniox", "<KLASSENNAME>"),
}


def available_candidates() -> list[str]:
    return sorted(CANDIDATES)


def load_candidate(name: str) -> Candidate:
    if name not in CANDIDATES:
        raise ValueError(
            f"Unknown candidate {name!r}. Available: {', '.join(CANDIDATES)}"
        )
    module_name, class_name = CANDIDATES[name]
    return getattr(importlib.import_module(module_name), class_name)()


def run_benchmark(config: BenchmarkConfig) -> list[RunRecord]:
    run_dir = config.output_dir / (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:8]
    )
    (run_dir / "audio").mkdir(parents=True, exist_ok=False)

    # Load candidates before starting cases so configuration errors fail early.
    candidates = {name: load_candidate(name) for name in config.candidates}

    # Store speaker, direction and dialogue per case; reference translations are not sent to providers.
    (run_dir / "cases.json").write_text(
        json.dumps(
            [asdict(case) for case in config.cases],
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    records: list[RunRecord] = []
    for name, candidate in candidates.items():
        for case in config.cases:
            for repetition in range(1, config.repetitions + 1):
                record = _run_one(candidate, case, repetition, run_dir)
                records.append(record)
                _append_record(record, run_dir)
                print(
                    f"[{'ERROR' if record.error else 'ok'}] {name} | {case.id} | rep {repetition}"
                )
    return records


def _run_one(
    candidate: Candidate, case: BenchmarkCase, repetition: int, run_dir: Path
) -> RunRecord:
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    result, error, audio_file = None, None, None
    wall_ms = None
    try:
        result = candidate.translate(
            case.audio_path,
            case.source_language,
            case.target_language,
        )
        wall_ms = (time.perf_counter() - start) * 1000.0
        if result.translated_audio is not None:
            destination = f"audio/{candidate.name}__{case.id}__r{repetition}.wav"
            (run_dir / destination).write_bytes(result.translated_audio)
            audio_file = destination
    except Exception as exc:  # Keep a failed case from stopping other cases.
        error = f"{type(exc).__name__}: {exc}"
    if wall_ms is None:
        wall_ms = (time.perf_counter() - start) * 1000.0
    return RunRecord(
        candidate=candidate.name,
        case_id=case.id,
        repetition=repetition,
        started_at=started_at,
        runner_wall_time_ms=round(wall_ms, 1),
        result=result,
        error=error,
        audio_file=audio_file,
    )


def _append_record(record: RunRecord, run_dir: Path) -> None:
    data = asdict(record)
    if data["result"] is not None:
        data["result"].pop(
            "translated_audio", None
        )  # Audio bytes are stored separately as WAV, not embedded in JSON.
    with (run_dir / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")


# new: runner should read the source and target language from the metadata file, not from the command line
def load_cases_from_metadata(metadata_path: Path) -> list[BenchmarkCase]:
    meta = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    base_dir = metadata_path.parent
    cases = []
    for turn in meta["turns"]:
        audio_path = base_dir / turn["audio_file"]
        if not audio_path.is_file():
            fallback = base_dir / Path(turn["audio_file"]).name
            if fallback.is_file():
                audio_path = fallback
            else:
                raise SystemExit(
                    f"Audio file not found: {audio_path} (also tried {fallback})"
                )

        cases.append(
            BenchmarkCase(
                id=f"{meta['dialogue_id']}_{turn['turn_id']}",
                audio_path=audio_path,
                source_language=turn["source_language"],
                target_language=turn["target_language"],
                reference=turn.get("reference_translation"),
                tags={
                    "dialogue_id": meta["dialogue_id"],
                    "turn_id": turn["turn_id"],
                    "speaker": turn["speaker"],
                    "metadata_file": str(metadata_path),
                },
            )
        )
    return cases


# end new


def main() -> None:
    # new main part. Pasing --metadata is preferred, but --audio with --source and --target is still supported.
    parser = argparse.ArgumentParser(description="Run the live translation benchmark")
    parser.add_argument(
        "--candidates", nargs="+", required=True, choices=available_candidates()
    )
    parser.add_argument(
        "--metadata",
        nargs="+",
        type=Path,
        help="Dialogue metadata JSON file(s). Languages are read per turn.",
    )
    parser.add_argument(
        "--audio", nargs="+", type=Path, help="WAV files (alternative to --metadata)"
    )
    parser.add_argument("--source", help="Source language (with --audio)")
    parser.add_argument("--target", help="Target language (with --audio)")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    if args.metadata:
        cases = [c for m in args.metadata for c in load_cases_from_metadata(m)]
    elif args.audio and args.source and args.target:
        cases = [
            BenchmarkCase(
                id=p.stem,
                audio_path=p,
                source_language=args.source,
                target_language=args.target,
            )
            for p in args.audio
        ]
    else:
        parser.error(
            "Use either --metadata, or --audio together with --source and --target"
        )

    records = run_benchmark(
        BenchmarkConfig(
            candidates=args.candidates,
            cases=cases,
            repetitions=args.repetitions,
            output_dir=args.output_dir,
        )
    )
    failed = sum(1 for r in records if r.error)
    print(f"{len(records)} runs, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
