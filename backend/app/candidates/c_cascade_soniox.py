"""Cascade candidate with all stages from Soniox: recognition and translation, then speech output.

Soniox recognizes and translates in one streaming call; each translated segment
goes to Soniox TTS as soon as Soniox detects an endpoint. Timing, TTFA basis and
cost recording follow the Deepgram cascade.
"""

import math
import time
import wave
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

from app.benchmark.cascade_metrics import segment_metrics_ms
from app.benchmark.cascade_pipeline import run_cascade
from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.benchmark.glossary import Glossary, GlossarySupport
from app.candidates.c_deepgram_deepl_elevenlabs import (
    _load_env,
    _ms,
    env_float,
    is_audible,
    join_wav_segments,
)
from app.core.interfaces import Candidate
from app.core.models import (
    CandidateResult,
    STTSegment,
    SynthesizedSegment,
    TranslatedSegment,
)
from app.integrations.i_deepgram import normalize_language
from app.integrations.i_openai import SILENCE_PEAK
from app.integrations.i_soniox import MODEL as STT_MODEL_ID
from app.integrations.i_soniox import TTS_MODEL as TTS_MODEL_ID
from app.integrations.i_soniox import TTS_SAMPLE_RATE as SAMPLE_RATE
from app.integrations.i_soniox import SonioxTranslatingSTTProvider, SonioxTTSProvider


class PassThroughTranslation:
    """Soniox has already translated each segment; this stage forwards the text unchanged."""

    name = "soniox"

    def translate(
        self, text: str, *, source_language: str, target_language: str
    ) -> str:
        return text

    def close(self) -> None:
        pass


class SonioxCascadeCandidate(Candidate):
    name = "cascade_soniox"
    provider = "soniox"
    architecture = "cascade"
    # Soniox gets the terms as context: terms for recognition, translation_terms
    # for the translation.
    glossary_support = GlossarySupport(stt=True, translation=True)

    def __init__(
        self,
        *,
        warm_up: bool = True,
        tts_timeout_seconds: float = 10.0,
        tts_speed: float | None = None,
        segment_pause_ms: float | None = None,
        max_endpoint_delay_ms: float | None = None,
    ) -> None:
        _load_env()
        self.warm_up = warm_up
        self.tts_timeout_seconds = tts_timeout_seconds
        # Optional .env settings: SONIOX_TTS_SPEED (0.7-1.3), CASCADE_SEGMENT_PAUSE_MS
        # and SONIOX_MAX_ENDPOINT_DELAY_MS (500-3000).
        self.tts_speed = (
            tts_speed if tts_speed is not None else env_float("SONIOX_TTS_SPEED", 1.0)
        )
        if not math.isfinite(self.tts_speed) or not 0.7 <= self.tts_speed <= 1.3:
            raise ValueError("TTS speed must be between 0.7 and 1.3.")
        self.segment_pause_ms = (
            segment_pause_ms
            if segment_pause_ms is not None
            else env_float("CASCADE_SEGMENT_PAUSE_MS", 0.0)
        )
        if (
            not math.isfinite(self.segment_pause_ms)
            or not 0 <= self.segment_pause_ms <= 2000
        ):
            raise ValueError("Segment pause must be between 0 and 2000 ms.")
        delay = (
            max_endpoint_delay_ms
            if max_endpoint_delay_ms is not None
            else env_float("SONIOX_MAX_ENDPOINT_DELAY_MS", 1500.0)
        )
        # Soniox accepts whole milliseconds between 500 and 3000.
        if not math.isfinite(delay) or delay != int(delay) or not 500 <= delay <= 3000:
            raise ValueError(
                "Max endpoint delay must be a whole number between 500 and 3000 ms."
            )
        self.max_endpoint_delay_ms = int(delay)
        self.price_config = load_price_config(self.name)
        self.glossary: Glossary | None = None

    def set_glossary(self, glossary: Glossary) -> None:
        """Use the glossary terms for every following turn."""
        self.glossary = glossary

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        source_code = normalize_language(source_language)
        target_code = normalize_language(target_language)

        audio_segments: list[bytes] = []
        audio_timings: list[dict[str, object]] = []
        skipped_segments: list[dict[str, object]] = []
        first_chunk_at: float | None = None
        first_audible_chunk_at: float | None = None
        last_audible_chunk_at: float | None = None
        first_segment_at: float | None = None
        last_segment_at: float | None = None
        tts_characters = 0
        tts_audio_seconds = 0.0
        started_at = 0.0

        def receive_chunk(segment: TranslatedSegment, chunk: bytes) -> None:
            nonlocal first_chunk_at, first_audible_chunk_at, last_audible_chunk_at
            received_at = time.perf_counter() - started_at
            if first_chunk_at is None:
                first_chunk_at = received_at
            if is_audible(chunk):
                if first_audible_chunk_at is None:
                    first_audible_chunk_at = received_at
                last_audible_chunk_at = received_at

        def receive_audio(segment: SynthesizedSegment) -> None:
            nonlocal first_segment_at, last_segment_at
            nonlocal tts_characters, tts_audio_seconds
            if first_segment_at is None:
                first_segment_at = time.perf_counter() - started_at
            # Same clock as audio_finished_at_seconds (relative to started_at).
            last_segment_at = max(last_segment_at or 0.0, segment.completed_at_seconds)
            audio_segments.append(segment.audio)
            tts_characters += len(segment.source.text)
            with wave.open(BytesIO(segment.audio), "rb") as audio:
                tts_audio_seconds += audio.getnframes() / audio.getframerate()
            audio_timings.append(
                {
                    "segment_id": segment.source.source.segment_id,
                    "queue_wait_ms": _ms(segment.queue_wait_seconds),
                    "synthesis_ms": _ms(segment.synthesis_seconds),
                    "completed_at_ms": _ms(segment.completed_at_seconds),
                }
            )

        def skip(segment: STTSegment, reason: str) -> None:
            skipped_segments.append(
                {"segment_id": segment.segment_id, "reason": reason}
            )

        # Glossary terms for this turn's direction (base codes, e.g. "de" for "de-DE").
        source_base, target_base = source_code.split("-")[0], target_code.split("-")[0]
        terms = self.glossary.terms_for(source_base) if self.glossary else []
        translation_terms = (
            self.glossary.pairs_for(source_base, target_base) if self.glossary else []
        )
        stt_provider = SonioxTranslatingSTTProvider(
            target_language=target_code,
            max_endpoint_delay_ms=self.max_endpoint_delay_ms,
            terms=terms,
            translation_terms=translation_terms,
        )
        preparation_started = time.perf_counter()
        with ExitStack() as resources:
            # Create TTS first so a missing key fails before any API call.
            tts_provider = SonioxTTSProvider(
                target_language=target_code,
                timeout_seconds=self.tts_timeout_seconds,
                speed=self.tts_speed,
            )
            resources.callback(tts_provider.close)
            # Open the TTS connection before the measurement starts.
            if self.warm_up:
                tts_provider.warm_up()
            started_at = time.perf_counter()
            translated_segments = run_cascade(
                audio_path,
                stt_provider=stt_provider,
                translation_provider=PassThroughTranslation(),
                source_language=source_code,
                target_language=target_code,
                tts_provider=tts_provider,
                on_audio=receive_audio,
                on_audio_chunk=receive_chunk,
                on_skipped_segment=skip,
                started_at=started_at,
            )
        finished_at = time.perf_counter()

        metadata = stt_provider.metadata
        if metadata is None:
            raise RuntimeError("Soniox did not provide session metadata.")
        input_start = metadata.audio_started_at_seconds

        def since_input(seconds: float | None) -> float | None:
            if seconds is None or input_start is None:
                return None
            return seconds - input_start

        input_end = metadata.audio_finished_at_seconds
        completion_lag_ms = (
            _ms(last_segment_at - input_end)
            if last_segment_at is not None and input_end is not None
            else None
        )

        translated_audio = (
            join_wav_segments(audio_segments, self.segment_pause_ms)
            if audio_segments
            else None
        )
        output_duration_s = None
        if translated_audio is not None:
            with wave.open(BytesIO(translated_audio), "rb") as audio:
                output_duration_s = audio.getnframes() / audio.getframerate()

        source_transcript = " ".join(
            text for _, text in sorted(metadata.original_texts.items()) if text
        )
        translated_transcript = " ".join(
            segment.text.strip()
            for segment in translated_segments
            if segment.text.strip()
        )

        # Usage as billed: audio sent to recognition and translation, and generated speech.
        usage = {
            "stt_mt": {"audio_seconds": metadata.audio_duration_seconds},
            "tts": {"characters": tts_characters, "audio_seconds": tts_audio_seconds},
        }
        costs = calculate_costs(usage, self.price_config) if self.price_config else None

        return CandidateResult(
            provider=self.provider,
            architecture=self.architecture,
            source_language=source_code,
            target_language=target_language,
            source_transcript=source_transcript or None,
            translated_transcript=translated_transcript or None,
            translated_audio=translated_audio,
            time_to_first_audio_ms=_ms(since_input(first_audible_chunk_at)),
            # Timeline in seconds since the input started (source_start = 0).
            source_start=0.0,
            source_end=since_input(input_end),
            first_target_audio=since_input(first_audible_chunk_at),
            target_end=since_input(last_audible_chunk_at),
            total_processing_time_ms=(finished_at - started_at) * 1000.0,
            candidate=self.name,
            model=f"soniox {STT_MODEL_ID} + {TTS_MODEL_ID}",
            input_audio_duration_s=metadata.audio_duration_seconds,
            output_audio_duration_s=output_duration_s,
            output_sample_rate=SAMPLE_RATE if translated_audio is not None else None,
            cost_usd=total_usd(costs) if costs else None,
            metadata={
                "ttfa_basis": "input_send_start_to_first_non_silent_tts_chunk",
                "silence_peak": SILENCE_PEAK,
                "time_to_first_chunk_ms": _ms(since_input(first_chunk_at)),
                "time_to_first_complete_segment_ms": _ms(since_input(first_segment_at)),
                "completion_lag_ms": completion_lag_ms,
                "setup_ms": (started_at - preparation_started) * 1000.0,
                "total_including_setup_ms": (finished_at - preparation_started)
                * 1000.0,
                "warm_up_enabled": self.warm_up,
                "tts_speed": self.tts_speed,
                "tts_voice": tts_provider.voice,
                "segment_pause_ms": self.segment_pause_ms,
                "max_endpoint_delay_ms": self.max_endpoint_delay_ms,
                "glossary_stt_terms": len(terms),
                "glossary_translation_terms": len(translation_terms),
                "requested_source_language": source_language,
                "requested_target_language": target_language,
                "service_target_language": target_code,
                "synthesized_segments": len(audio_segments),
                "translated_segments": len(translated_segments),
                "skipped_segments": skipped_segments,
                # Per-segment times in ms; *_at_ms values are relative to the measurement start.
                # received_at_ms is when Soniox delivered the translated segment.
                "input_started_at_ms": _ms(input_start),
                "segments": segment_metrics_ms(translated_segments),
                "audio_segments": audio_timings,
                "usage": usage,
                "costs": costs,
            },
        )
