
"""Shared interfaces for benchmark candidates and streaming providers."""

from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Protocol

from app.core.models import CandidateResult, StageResult, STTSegment


# Interface for complete benchmark candidates

class Candidate(Protocol):
    """Shared interface for S2S and cascade candidates."""

    name: str
    provider: str
    architecture: str

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        """Process one audio file in one translation direction.

        The candidate owns audio preparation, language mapping and API calls.
        Return complete WAV bytes, or None for text-only output. The runner persists audio separately.
        Unavailable transcripts and first-audio latency may be None.
        """
        ...


# Existing file-based benchmark interfaces

class STTCandidate(Protocol):
    """Interface for one file-based STT stage."""

    name: str

    def transcribe(self, wav_path: str) -> StageResult:
        ...


class TranslationCandidate(Protocol):
    """Interface for one translation stage."""

    name: str

    def translate(self, text: str) -> StageResult:
        ...


class TTSCandidate(Protocol):
    """Interface for one TTS stage with file output."""

    name: str

    def synthesize(
        self,
        text: str,
        output_path: str,
    ) -> StageResult:
        ...


# Streaming cascade interfaces

class StreamingSTTProvider(Protocol):
    name: str

    def stream(
        self,
        audio_path: Path,
        on_segment: Callable[[STTSegment], None],
        *,
        started_at: float,
        source_language: str,
        cancel_event: Event,
    ) -> None:
        """Deliver STT segments sequentially in reception order.

        Use source_language for this stream and stop promptly when cancel_event is set.
        started_at is the common time.perf_counter() origin;
        received_at_seconds is relative to that origin.
        Final segments have unique IDs within this stream. No callbacks may
        occur after return. Propagate failures as exceptions.
        """
        ...


class TranslationProvider(Protocol):
    name: str

    def translate(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str,
    ) -> str:
        """Translate text; report failures as exceptions."""
        ...


class TTSProvider(Protocol):
    name: str

    def synthesize(self, text: str) -> bytes:
        """Generate audio; report failures as exceptions."""
        ...

    @property
    def audio_format(self) -> str:
        """Output audio format, for example mp3. Read-only implementations are allowed."""
        ...
