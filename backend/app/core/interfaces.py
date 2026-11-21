
"""
Einheitliche Schnittstellen für Benchmark-Kandidaten und Streaming-Provider.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from backend.app.core.models import CandidateResult, StageResult, STTSegment


# Schnittstelle für vollständige Benchmark-Kandidaten

class Candidate(Protocol):
    """Gemeinsame Schnittstelle für S2S- und Kaskaden-Kandidaten."""

    name: str
    provider: str
    architecture: str

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        """Verarbeitet eine Audiodatei in einer Übersetzungsrichtung.

        Der Kandidat übernimmt providerspezifische Audioaufbereitung,
        Sprachcodes und Integrationsaufrufe.

        Das Ergebnis enthält übersetztes Audio als vollständige
        WAV-Datei in bytes. Nicht verfügbare Transkripte und die
        unbekannte Zeit bis zur ersten Audioausgabe werden mit
        None angegeben.
        """
        ...


# Bestehende Schnittstellen für dateibasierte Benchmarks

class STTCandidate(Protocol):
    """Schnittstelle für einen einzelnen STT-Schritt."""

    name: str

    def transcribe(self, wav_path: str) -> StageResult:
        ...


class TranslationCandidate(Protocol):
    """Schnittstelle für einen einzelnen Übersetzungsschritt."""

    name: str

    def translate(self, text: str) -> StageResult:
        ...


class TTSCandidate(Protocol):
    """Schnittstelle für einen einzelnen TTS-Schritt mit Dateiausgabe."""

    name: str

    def synthesize(
        self,
        text: str,
        output_path: str,
    ) -> StageResult:
        ...


# Schnittstellen für die Streaming-Kaskade

class StreamingSTTProvider(Protocol):
    name: str

    def stream(
        self,
        audio_path: str,
        on_segment: Callable[[STTSegment], None],
        *,
        started_at: float,
    ) -> None:
        """Liefert STT-Segmente in Empfangsreihenfolge.

        started_at ist der gemeinsame time.perf_counter()-Startwert.
        received_at_seconds wird relativ zu diesem Wert gemessen.

        on_segment wird für jedes Segment nacheinander aufgerufen.
        Finale Segmente besitzen innerhalb des Streams eindeutige IDs.

        Nach Rückkehr werden keine weiteren Segmente geliefert.
        Fehler werden als Exceptions weitergegeben.
        """
        ...


class TranslationProvider(Protocol):
    name: str

    def translate(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
    ) -> str:
        """Übersetzt einen Text; Fehler werden als Exceptions gemeldet."""
        ...


class TTSProvider(Protocol):
    name: str

    def synthesize(self, text: str) -> bytes:
        """Erzeugt Audiodaten; Fehler werden als Exceptions gemeldet."""
        ...

    @property
    def audio_format(self) -> str:
        """Format der zurückgegebenen Audiodaten, beispielsweise mp3."""
        ...
