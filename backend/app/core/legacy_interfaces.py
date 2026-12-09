"""Contracts for the legacy file-based benchmark."""
from typing import Protocol
from app.core.legacy_models import StageResult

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


