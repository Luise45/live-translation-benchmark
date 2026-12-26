"""Run configured benchmark cases and persist results; provider logic stays in candidates."""

import argparse
import importlib
import json
import logging
import os
import shutil
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from app.benchmark.data_prep.audio_io import load_mono, temp_wav
from app.benchmark.data_prep.degradations import degrade
from app.benchmark.levels import load_level
from app.core.errors import (
    SUCCESS,
    classify_error,
    log_benchmark_error,
    retry_delay_s,
    sanitize_detail,
    should_retry,
)
from app.core.interfaces import Candidate
from app.core.models import BenchmarkCase, BenchmarkConfig, Condition, Level, RunRecord

DEFAULT_SEED = 42  # same base seed as make_variants.py

logger = logging.getLogger(__name__)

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
    "deepl_voice_s2s": ("app.candidates.c_deepl_voice", "DeepLVoiceCandidate"),
    "cascade_aws": ("app.candidates.c_aws", "AWSCascadeCandidate"),
    # "soniox": ("app.candidates.c_soniox", "<KLASSENNAME>"),
    "cascade_soniox": ("app.candidates.c_cascade_soniox", "SonioxCascadeCandidate"),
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


def run_benchmark(
    config: BenchmarkConfig,
    conditions: list[Condition] | None = None,
    degrade_speakers: list[str] | None = None,
    keep_degraded: bool = False,
    level: Level | None = None,
) -> list[RunRecord]:
    conditions = conditions or []
    if degrade_speakers is None:
        degrade_speakers = Level(name="", cases=[]).degrade_speakers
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
    # Store the level actually used, so the run can be traced and repeated.
    if level is not None:
        (run_dir / "level.json").write_text(
            json.dumps(asdict(level), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    records: list[RunRecord] = []
    for name, candidate in candidates.items():
        for case in config.cases:
            for condition in _conditions_for(case, conditions, degrade_speakers):
                label = (
                    "unmodified"
                    if condition is None
                    else f"{condition.factor}/{condition.level}"
                )
                for repetition in range(1, config.repetitions + 1):
                    record = _run_one(
                        candidate,
                        case,
                        repetition,
                        run_dir,
                        condition,
                        keep_degraded,
                        max_attempts=config.max_attempts,
                    )
                    records.append(record)
                    _append_record(record, run_dir)
                    status = f"ERROR {record.error_category}" if record.error else "ok"
                    retries = (
                        f" | attempts {record.attempts}" if record.attempts > 1 else ""
                    )
                    print(
                        f"[{status}] {name} | {case.id} | {label} | rep {repetition}{retries}"
                    )
    return records


def _conditions_for(
    case: BenchmarkCase, conditions: list[Condition], degrade_speakers: list[str]
) -> list[Condition | None]:
    """Conditions to run for one case; None means the original audio is sent unmodified."""
    if not conditions:
        return [None]  # level without conditions, e.g. baseline
    if case.tags.get("speaker") in degrade_speakers:
        return list(
            conditions
        )  # degraded turns: only the conditions applied to baseline, no extra unmodified run
    return [None]  # e.g. agent turns: once, unmodified


def _input_audio(
    case: BenchmarkCase, condition: Condition | None, seed: int | None
) -> AbstractContextManager[Path]:
    """Path to send to the candidate: the original file, or a temporary degraded copy deleted afterwards."""
    if condition is None:
        return nullcontext(case.audio_path)
    audio, sr = load_mono(case.audio_path)
    return temp_wav(degrade(audio, sr, condition, seed), sr)


def _run_name(
    candidate_name: str, case_id: str, condition: Condition | None, repetition: int
) -> str:
    """File name stem for one run; the condition is part of it so runs do not overwrite each other."""
    if condition is None:
        return f"{candidate_name}__{case_id}__r{repetition}"
    return f"{candidate_name}__{case_id}__{condition.factor}-{condition.level}__r{repetition}"


def _run_one(
    candidate: Candidate,
    case: BenchmarkCase,
    repetition: int,
    run_dir: Path,
    condition: Condition | None = None,
    keep_degraded: bool = False,
    max_attempts: int = 1,
) -> RunRecord:
    """Run one case; on a retryable error repeat it up to max_attempts times.

    Every error is classified (core/errors.py). The record keeps the result or the
    last error, the number of attempts and the error classes of earlier attempts.
    """
    seed = None if condition is None else DEFAULT_SEED + repetition - 1
    started_at = datetime.now(timezone.utc).isoformat()
    retry_errors: list[str] = []
    attempt = 1
    while True:
        result, error, audio_file, wall_ms = _attempt_once(
            candidate, case, repetition, run_dir, condition, seed, keep_degraded
        )
        if error is None:
            break
        log_benchmark_error(logger, error)
        if not should_retry(error, attempt, max_attempts):
            break
        retry_errors.append(type(error).__name__)
        time.sleep(retry_delay_s(error, attempt))
        attempt += 1

    return RunRecord(
        candidate=candidate.name,
        case_id=case.id,
        repetition=repetition,
        started_at=started_at,
        runner_wall_time_ms=round(wall_ms, 1),
        result=result,
        error=None if error is None else error.detail,
        audio_file=audio_file,
        condition=condition,
        seed=seed,
        status=SUCCESS if error is None else error.status,
        error_category=None if error is None else type(error).__name__,
        failure_category=None if error is None else error.failure_category,
        attempts=attempt,
        retry_errors=retry_errors,
    )


def _attempt_once(candidate, case, repetition, run_dir, condition, seed, keep_degraded):
    """One call of the candidate. Returns (result, classified error or None, audio_file, wall_ms)."""
    result, error, audio_file = None, None, None
    start, wall_ms = None, None
    try:
        with _input_audio(case, condition, seed) as audio_path:
            if condition is not None and keep_degraded:
                (run_dir / "degraded").mkdir(exist_ok=True)
                shutil.copy(
                    audio_path,
                    run_dir
                    / "degraded"
                    / f"{_run_name(candidate.name, case.id, condition, repetition)}.wav",
                )
            # Timing starts after degradation, so it measures only the candidate call.
            start = time.perf_counter()
            result = candidate.translate(
                audio_path,
                case.source_language,
                case.target_language,
            )
            wall_ms = (time.perf_counter() - start) * 1000.0
        if result.translated_audio is not None:
            destination = (
                f"audio/{_run_name(candidate.name, case.id, condition, repetition)}.wav"
            )
            (run_dir / destination).write_bytes(result.translated_audio)
            audio_file = destination
    except Exception as exc:  # Keep a failed case from stopping other cases.
        error = classify_error(exc)
        if not error.detail:
            error.detail = sanitize_detail(f"{type(exc).__name__}: {exc}")
        result, audio_file = None, None
    if wall_ms is None:
        wall_ms = 0.0 if start is None else (time.perf_counter() - start) * 1000.0
    return result, error, audio_file, wall_ms


def _append_record(record: RunRecord, run_dir: Path) -> None:
    data = asdict(record)
    if data["result"] is not None:
        data["result"].pop(
            "translated_audio", None
        )  # Audio bytes are stored separately as WAV, not embedded in JSON.
    with (run_dir / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")


def _data_dir() -> Path:
    """Return the folder with the dialogue metadata, from BENCHMARK_DATA_DIR in .env."""
    load_dotenv()
    value = os.getenv("BENCHMARK_DATA_DIR")
    if not value:
        raise ValueError(
            "Set BENCHMARK_DATA_DIR in .env to the folder with the dialogue metadata."
        )
    data_dir = Path(value).expanduser()
    if not data_dir.is_dir():
        raise ValueError(f"BENCHMARK_DATA_DIR is not a folder: {data_dir}")
    return data_dir


def find_metadata(dialogue_ids: list[str], data_dir: Path) -> dict[str, Path]:
    """Find the metadata file for each dialogue ID by its "dialogue_id" field.

    Searches all JSON files below data_dir; folder and file names do not matter.
    Raises ValueError if an ID is missing or found in more than one file.
    """
    found: dict[str, list[Path]] = {dialogue_id: [] for dialogue_id in dialogue_ids}
    for path in sorted(data_dir.rglob("*.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue  # not a readable JSON file, e.g. unrelated data
        if isinstance(meta, dict) and meta.get("dialogue_id") in found:
            found[meta["dialogue_id"]].append(path)

    missing = [d for d, paths in found.items() if not paths]
    if missing:
        raise ValueError(
            f"No metadata with dialogue_id {', '.join(missing)} in {data_dir}"
        )
    duplicates = {d: paths for d, paths in found.items() if len(paths) > 1}
    if duplicates:
        details = "; ".join(
            f"{d}: {', '.join(map(str, p))}" for d, p in duplicates.items()
        )
        raise ValueError(f"dialogue_id found in more than one file: {details}")
    return {d: paths[0] for d, paths in found.items()}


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


def cases_for_level(level: Level, data_dir: Path) -> list[BenchmarkCase]:
    """Build the cases of a level: find its dialogues, keep only turns of level.speakers."""
    metadata_files = find_metadata(level.cases, data_dir)
    cases = [
        case
        for dialogue_id in level.cases
        for case in load_cases_from_metadata(metadata_files[dialogue_id])
        if case.tags.get("speaker") in level.speakers
    ]
    if not cases:
        raise ValueError(
            f"Level {level.name!r}: no turns for speakers {level.speakers}"
        )
    return cases


# end new


def run_level(
    level_name: str,
    candidates: list[str],
    output_dir: Path,
    keep_degraded: bool = False,
    max_attempts: int = 1,
) -> list[RunRecord]:
    """Run all cases of a level from levels.yaml; config errors are raised before any API call."""
    level = load_level(level_name)
    if keep_degraded and level.conditions:
        print(
            "Note: degraded copies are kept in results/<run>/degraded/. "
            "They contain the original voice recordings; "
            "check consent and license compliance before sharing them."
        )
        if any(c.factor == "noise" for c in level.conditions):
            print(
                "Warning: noise copies also contain third-party noise recordings; "
                "check the noise license."
            )
    cases = cases_for_level(level, _data_dir())
    config = BenchmarkConfig(
        candidates=candidates,
        cases=cases,
        repetitions=level.repetitions,
        output_dir=output_dir,
        max_attempts=max_attempts,
    )
    return run_benchmark(
        config,
        conditions=level.conditions,
        degrade_speakers=level.degrade_speakers,
        keep_degraded=keep_degraded,
        level=level,
    )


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
    parser.add_argument(
        "--level",
        help="Level name from levels.yaml (alternative to --metadata/--audio)",
    )
    parser.add_argument(
        "--keep-degraded",
        action="store_true",
        help="Keep a copy of each degraded input in results/<run>/degraded/",
    )
    parser.add_argument(
        "--repetitions", type=int, default=None
    )  # None = not passed; lets main() reject it with --level. Defaults to 1 below.
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help="Attempts per run for retryable errors (default 1 = no retries). "
        "Only errors before the provider started processing are retried.",
    )
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")

    if args.level and (args.metadata or args.audio):
        parser.error("Use only one of --level, --metadata or --audio")

    if args.level:
        ignored = [
            flag
            for flag, value in (
                ("--repetitions", args.repetitions),
                ("--source", args.source),
                ("--target", args.target),
            )
            if value is not None
        ]
        if ignored:
            parser.error(
                f"{', '.join(ignored)} cannot be used with --level; "
                "repetitions come from levels.yaml, languages from the metadata"
            )

    # --metadata reads languages per turn from the metadata file,
    # so --source/--target would be silently ignored.
    if args.metadata and (args.source or args.target):
        parser.error(
            "--source/--target cannot be used with --metadata; "
            "languages are read per turn from the metadata"
        )

    if args.level:
        try:
            records = run_level(
                args.level,
                args.candidates,
                args.output_dir,
                args.keep_degraded,
                max_attempts=args.max_attempts,
            )
        except ValueError as exc:  # config error, raised before any API call
            parser.error(str(exc))
    else:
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
                "Use one of: --level, --metadata, or --audio with --source and --target"
            )
        records = run_benchmark(
            BenchmarkConfig(
                candidates=args.candidates,
                cases=cases,
                repetitions=args.repetitions
                or 1,  # default 1 if --repetitions was not passed
                output_dir=args.output_dir,
                max_attempts=args.max_attempts,
            )
        )
    failed = sum(1 for r in records if r.error)
    print(f"{len(records)} runs, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
