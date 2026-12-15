"""Gemini 4 Live Translate over the shared Gemini Live WebSocket."""

import os
import tempfile
import time
from pathlib import Path

from app.candidates.c_gemini import (
    _load_env,
    _wav_duration_s,
    prepare_audio,
    to_gemini_language,
)
from app.core.interfaces import Candidate, CandidateResult
from app.integrations import i_gemini

MODEL = "gemini-4-live-translate"

# Paid-tier estimate, including trailing silence received from Google.
# https://ai.google.dev/gemini-api/docs/pricing#gemini-4-live-translate
PRICING = {
    "input_usd_per_1m_tokens": 3.50,
    "output_usd_per_1m_tokens": 21.00,
    "audio_tokens_per_second": 25,
}


class Gemini4Candidate(Candidate):
    name = "gemini_4_live_translate"
    provider = "google"
    architecture = "s2s"

    def __init__(self) -> None:
        _load_env()
        self.voice = os.getenv("GEMINI_4_VOICE", "").strip() or None

    def translate(
        self, audio_path: Path, source_language: str, target_language: str
    ) -> CandidateResult:
        source = to_gemini_language(source_language)
        target = to_gemini_language(target_language)
        timestamps = {}

        with tempfile.TemporaryDirectory(prefix="gemini4_") as tmp:
            prepared, conversion = prepare_audio(Path(audio_path), Path(tmp))
            duration = _wav_duration_s(prepared)
            output = Path(tmp) / "translated.wav"
            start = time.perf_counter()
            original, translation, latency = i_gemini.translate(
                prepared,
                output,
                target,
                model=MODEL,
                voice=self.voice,
                raw_timestamps_s=timestamps,
            )
            # Exclude the idle wait, even if speech ended before the input.
            end = max(timestamps["input_end"], timestamps["last_speech_audio"])
            cost = (
                PRICING["audio_tokens_per_second"]
                * (
                    duration * PRICING["input_usd_per_1m_tokens"]
                    + latency["received_output_seconds"]
                    * PRICING["output_usd_per_1m_tokens"]
                )
                / 1e6
            )
            return CandidateResult(
                candidate=self.name,
                provider=self.provider,
                architecture=self.architecture,
                model=MODEL,
                source_language=source,
                target_language=target,
                source_transcript=original.strip() or None,
                translated_transcript=translation.strip() or None,
                translated_audio=output.read_bytes(),
                time_to_first_audio_ms=latency["first_audio_latency_ms"],
                total_processing_time_ms=round((end - start) * 1000, 1),
                input_audio_duration_s=round(duration, 3),
                output_audio_duration_s=round(_wav_duration_s(output), 3),
                output_sample_rate=i_gemini.OUTPUT_SAMPLE_RATE,
                cost_usd=round(cost, 6),
                metadata={
                    "status": "timeout" if latency["timed_out"] else "ok",
                    "raw_timestamps_s": timestamps,
                    "latency": latency,
                    "audio_conversion": conversion,
                    "pricing": PRICING,
                    "voice": self.voice,
                },
            )
