"""Gemini 4 Live Translate over the shared Gemini Live WebSocket."""

import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from app.benchmark.glossary import Glossary, GlossarySupport, prompt_instruction
from app.candidates.c_gemini import (
    _load_env,
    _wav_duration_s,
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
    # Live Translate has no glossary; translation terms go into the system instruction.
    glossary_support = GlossarySupport(translation=True, translation_via_prompt=True)

    def __init__(self) -> None:
        _load_env()
        self.instruction = (
            TRANSLATION_GUIDANCE if os.getenv("GEMINI_4_GUIDANCE") == "1" else None
        )
        self.voice = os.getenv("GEMINI_4_VOICE", "").strip() or None
        self.glossary: Glossary | None = None

    def set_glossary(self, glossary: Glossary) -> None:
        """Use the glossary term pairs for every following turn."""
        self.glossary = glossary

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
        pairs = self.glossary.pairs_for(source, target) if self.glossary else []
        # The guidance (if enabled) and the glossary lines are sent together.
        parts = [self.instruction, prompt_instruction(pairs)]
        instruction = "\n\n".join(part for part in parts if part) or None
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
                system_instruction=instruction,
                raw_timestamps_s=timestamps,
                tail_s=tail_s,
                diagnostics_dir=diagnostics,
            )
            # Exclude the idle wait, even if speech ended before the input.
            recording_end = timestamps.get("recording_end", timestamps["input_end"])
            end = max(recording_end, timestamps["last_speech_audio"])
            cost = (
                PRICING["audio_tokens_per_second"]
                * (
                    (duration + tail_s) * PRICING["input_usd_per_1m_tokens"]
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
                    "system_instruction": instruction,
                    "glossary_translation_terms": len(pairs),
                    "tail_s": tail_s,
                    "sent_input_duration_s": round(duration + tail_s, 3),
                    "diagnostics_dir": str(diagnostics) if diagnostics else None,
                },
            )
