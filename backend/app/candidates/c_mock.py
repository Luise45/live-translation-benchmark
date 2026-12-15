"""
Mock Speech-to-Speech candidate.

purpose:
Testet den Benchmark-Runner und das Ergebnisformat ohne externe API.

uses:
- core/interfaces.py, core/models.py

does not contain:
- echte Übersetzung
- API-Aufrufe
- Scoring
"""

import time
import wave
from pathlib import Path

from app.core.interfaces import Candidate, CandidateResult

SAMPLE_RATE = 24000


def _silent_wav(duration_s: float) -> bytes:
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(b"\x00\x00" * int(SAMPLE_RATE * duration_s))
    return buffer.getvalue()


def _input_duration_s(audio_path: Path) -> float:
    """Read the input WAV like a real provider would; reject files that are not mono PCM16."""
    with wave.open(str(audio_path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError(
                f"Expected mono PCM16 WAV, got {audio.getnchannels()} channel(s), "
                f"{8 * audio.getsampwidth()} bit: {audio_path}"
            )
        return audio.getnframes() / audio.getframerate()


class MockCandidate(Candidate):
    name = "mock_s2s"
    provider = "mock"
    architecture = "s2s"

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        start = time.perf_counter()
        duration_s = _input_duration_s(audio_path)

        return CandidateResult(
            provider=self.provider,
            architecture=self.architecture,
            source_language=source_language,
            target_language=target_language,
            source_transcript="[mock] source transcript",
            translated_transcript="[mock] translated transcript",
            translated_audio=_silent_wav(duration_s),
            time_to_first_audio_ms=10.0,
            total_processing_time_ms=round((time.perf_counter() - start) * 1000.0, 1),
            candidate=self.name,
            model="mock-model",
            input_audio_duration_s=round(duration_s, 3),
            output_audio_duration_s=round(duration_s, 3),
            output_sample_rate=SAMPLE_RATE,
            cost_usd=0.0,
            metadata={"mock": True},
        )
