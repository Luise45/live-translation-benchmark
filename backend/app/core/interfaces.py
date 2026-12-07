
"""Shared interfaces for benchmark candidates and streaming providers."""

from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Protocol

from app.core.models import CandidateResult, STTSegment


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
        The result field translated_audio holds complete WAV bytes, or None
        for text-only output. The runner persists audio separately.
        Unavailable transcripts and first-audio latency may be None.
        """
        ...


# Compatibility exports; implementations live with the legacy benchmark.
from app.core.legacy_interfaces import STTCandidate, TranslationCandidate, TTSCandidate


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

    def close(self) -> None:
        """Release connections; safe to call more than once."""
        ...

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

    def close(self) -> None:
        """Release connections; safe to call more than once."""
        ...

    def synthesize(self, text: str) -> bytes:
        """Generate audio; report failures as exceptions."""
        ...

    @property
    def audio_format(self) -> str:
        """Output audio format, for example mp3. Read-only implementations are allowed."""
        ...


class StreamingTTSProvider(TTSProvider, Protocol):
    """Optional chunk delivery in the TTS worker; complete output remains compatible."""

    def synthesize_stream(self, text: str, *, on_chunk: Callable[[bytes], None]) -> bytes:
        """Call on_chunk during reception, then return the complete audio file.

        Chunk encoding is provider-specific (ElevenLabs WAV mode: PCM16 mono,
        24 kHz). Callbacks must be short; callback errors stop reception.
        """
        ...
