"""Gemini 4 Live Translate over the shared Gemini Live WebSocket."""

import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.candidates.c_gemini import (
    _load_env,
    _wav_duration_s,
    build_usage,
    prepare_audio,
    to_gemini_language,
)
from app.core.interfaces import Candidate, CandidateResult
from app.integrations import i_gemini

MODEL = "gemini-4-live-translate"

# Shared across test cases. Never include a reference answer in the session.
TRANSLATION_GUIDANCE = (
    "Translate the entire customer service conversation into the configured target language. "
    "Preserve names, dates, amounts and currencies without converting them. "
    "When a speaker dictates an identifier digit by digit, speak every digit "
    "individually in the original order, including zeros. "
    "Translate corrections and repeated sequences in full, even at the end of an utterance."
)


class Gemini4Candidate(Candidate):
    name = "gemini_4_live_translate"
    provider = "google"
    architecture = "s2s"

    def __init__(self) -> None:
        _load_env()
        self.price_config = load_price_config(self.name)
        self.instruction = (
            TRANSLATION_GUIDANCE if os.getenv("GEMINI_4_GUIDANCE") == "1" else None
        )
        self.voice = os.getenv("GEMINI_4_VOICE", "").strip() or None

    def translate(
        self, audio_path: Path, source_language: str, target_language: str
    ) -> CandidateResult:
        tail_s = int(os.getenv("GEMINI_4_TAIL_S", "0"))
        if not 0 <= tail_s <= 10:
            raise ValueError("GEMINI_4_TAIL_S must be between 0 and 10 seconds")
        debug_root = os.getenv("GEMINI_4_DIAGNOSTICS_DIR", "").strip()
        diagnostics = Path(debug_root) / uuid4().hex if debug_root else None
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
                system_instruction=self.instruction,
                raw_timestamps_s=timestamps,
                tail_s=tail_s,
                wait_before_send=True,
                diagnostics_dir=diagnostics,
            )
            # Exclude the idle wait, even if speech ended before the input.
            input_start = timestamps["input_start"]
            recording_end = timestamps.get("recording_end", timestamps["input_end"])
            end = max(recording_end, timestamps["last_speech_audio"])
            sent = duration + tail_s
            received = latency["received_output_seconds"]
            # Without both audio stages, even a non-empty total would be misleading.
            stages = (self.price_config or {}).get("stages", {})
            if not {"input_audio", "output_audio"}.issubset(stages):
                usage = {
                    "input_audio": {"audio_seconds": sent},
                    "output_audio": {"audio_seconds": received},
                }
                costs = cost = None
            else:
                usage = build_usage(sent, received, self.price_config)
                costs = calculate_costs(usage, self.price_config)
                cost = total_usd(costs)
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
                source_start=0.0,
                source_end=recording_end - input_start,
                first_target_audio=timestamps["first_speech_audio"] - input_start,
                target_end=timestamps["last_speech_audio"] - input_start,
                input_audio_duration_s=round(duration, 3),
                output_audio_duration_s=round(_wav_duration_s(output), 3),
                output_sample_rate=i_gemini.OUTPUT_SAMPLE_RATE,
                cost_usd=round(cost, 6) if cost is not None else None,
                metadata={
                    "status": "timeout" if latency["timed_out"] else "ok",
                    "raw_timestamps_s": timestamps,
                    "latency": latency,
                    "audio_conversion": conversion,
                    "usage": usage,
                    "costs": costs,
                    "usage_estimated": True,
                    "voice": self.voice,
                    "system_instruction": self.instruction,
                    "tail_s": tail_s,
                    "sent_input_duration_s": round(sent, 3),
                    "diagnostics_dir": str(diagnostics) if diagnostics else None,
                },
            )
