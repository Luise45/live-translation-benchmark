
"""Shared data models for the benchmark."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class StageResult:
    """Result of one processing stage."""

    stage: str
    model: str
    output: str
    latency_seconds: float
    error: str | None = None


@dataclass
class BenchmarkResult:
    """Results of the existing file-based cascade."""

    input_audio: str
    steps: list[StageResult] = field(default_factory=list)

    @property
    def total_latency_seconds(self) -> float:
        return sum(step.latency_seconds for step in self.steps)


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
    queue_wait_seconds: float = 0.0


@dataclass
class SynthesizedSegment:
    """Generated audio; queue, synthesis and completion times are in seconds."""

    source: TranslatedSegment
    audio: bytes
    audio_format: str
    provider: str
    synthesis_seconds: float
    completed_at_seconds: float
    queue_wait_seconds: float = 0.0
