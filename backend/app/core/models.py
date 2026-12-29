"""Shared data models for the benchmark."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TranslationResult:
    """Shared speech translation result."""

    provider: str
    architecture: str
    source_language: str
    target_language: str

    source_transcript: str | None
    translated_transcript: str | None
    translated_audio: bytes | None

    time_to_first_audio_ms: float | None
    total_processing_time_ms: float

    source_start: float | None = field(default=None, kw_only=True)
    source_end: float | None = field(default=None, kw_only=True)
    first_target_audio: float | None = field(default=None, kw_only=True)
    target_end: float | None = field(default=None, kw_only=True)


@dataclass
class CandidateResult(TranslationResult):
    """Translation result with benchmark metadata."""

    candidate: str
    model: str
    input_audio_duration_s: float
    output_audio_duration_s: float | None
    output_sample_rate: int | None
    cost_usd: float | None
    metadata: dict[str, object]


@dataclass
class BenchmarkCase:
    """A test case with input audio and a language direction."""

    id: str
    audio_path: Path
    source_language: str
    target_language: str
    reference: str | None = None
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class BenchmarkConfig:
    """Configuration of a benchmark run."""

    candidates: list[str]
    cases: list[BenchmarkCase]
    repetitions: int = 1
    output_dir: Path = Path("results")
    max_attempts: int = 1  # 1 = no retries; see core/errors.should_retry


@dataclass
class Condition:
    """One audio change applied to an unmodified turn, e.g. noise at 10 dB SNR."""

    factor: str  # key in data_prep.degradations.FACTORS
    level: str  # level name, e.g. "moderate" or "02"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Level:
    """One test level from configs/levels.yaml."""

    name: str
    cases: list[str]  # metadata files of the dialogues to run
    speakers: list[str] = field(
        default_factory=lambda: ["client", "agent"]
    )  # turns sent to candidate
    degrade_speakers: list[str] = field(
        default_factory=lambda: ["client"]
    )  # turns changed by conditions
    repetitions: int = 1
    conditions: list[Condition] = field(default_factory=list)
    checks: list[str] = field(
        default_factory=list
    )  # keys in performance_checks.evaluate_run.CHECKS


@dataclass
class RunRecord:
    """Result or error from one candidate execution."""

    candidate: str
    case_id: str
    repetition: int
    started_at: str
    runner_wall_time_ms: float
    result: CandidateResult | None
    error: str | None
    audio_file: str | None
    condition: Condition | None = None  # None = unmodified input
    seed: int | None = None
    # error handling (core/errors.py); status values from the scoring specification
    status: str | None = None  # SUCCESS, FAILED, UNSUPPORTED, BENCHMARK_ERROR, ...
    error_category: str | None = None  # error class, e.g. ProviderTimeoutError
    failure_category: str | None = None  # e.g. TIMEOUT, CONNECTION_DROP, RATE_LIMIT
    attempts: int = 1  # reliability uses only the first attempt
    retry_errors: list[str] = field(
        default_factory=list
    )  # error classes of earlier failed attempts


# Models for the provider-independent streaming cascade


@dataclass
class STTSegment:
    """Recognized speech segment with times in seconds."""

    segment_id: int
    text: str
    is_final: bool
    start_seconds: float | None = None
    duration_seconds: float | None = None
    received_at_seconds: float = 0.0
    speech_final: bool = False


@dataclass
class TranslatedSegment:
    """Translated segment; processing, queue and completion times are in seconds."""

    source: STTSegment
    text: str
    provider: str
    translation_seconds: float
    completed_at_seconds: float
    queue_wait_seconds: float | None = None


@dataclass
class SynthesizedSegment:
    """Generated audio; queue, synthesis and completion times are in seconds."""

    source: TranslatedSegment
    audio: bytes
    audio_format: str
    provider: str
    synthesis_seconds: float
    completed_at_seconds: float
    queue_wait_seconds: float | None = None
