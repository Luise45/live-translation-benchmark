"""Streaming cascade candidate: Deepgram Nova-3 -> DeepL -> ElevenLabs Flash v2.5.

Runs run_cascade, joins the segment WAVs into one translated_audio
and the segment texts into transcripts.

time_to_first_audio_ms: input send start to the first non-silent ElevenLabs
chunk (threshold i_openai.SILENCE_PEAK, as in the OpenAI candidate).
completion_lag_ms: end of input sending to the end of the last TTS segment.
total_processing_time_ms: starts after client setup and warm-up (on by default).
metadata also holds the first chunk of any content, the first complete
segment and the total including setup.
"""

import math
import os
import time
import wave
from array import array
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv

from app.benchmark.cascade_metrics import segment_metrics_ms
from app.benchmark.cascade_pipeline import run_cascade
from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.core.interfaces import Candidate
from app.core.models import (
    CandidateResult,
    STTSegment,
    SynthesizedSegment,
    TranslatedSegment,
)
from app.integrations.i_deepgram import (
    DEFAULT_ENDPOINTING_MS,
    DeepgramSTTProvider,
    normalize_language,
)
from app.integrations.i_deepl import DeepLTranslationProvider
from app.integrations.i_elevenlabs import MODEL_ID as TTS_MODEL_ID
from app.integrations.i_elevenlabs import (
    SAMPLE_RATE,
    ElevenLabsTTSProvider,
    validate_speed,
)
from app.integrations.i_openai import SILENCE_PEAK

STT_MODEL_ID = "nova-3"


def join_wav_segments(segments: list[bytes], pause_ms: float = 0.0) -> bytes:
    """Concatenate mono PCM16 24 kHz WAV segments, with an optional silent pause between them."""
    if not segments:
        raise ValueError("Expected at least one audio segment.")
    frames = []
    for index, data in enumerate(segments, start=1):
        with wave.open(BytesIO(data), "rb") as audio:
            params = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
            if params != (1, 2, SAMPLE_RATE):
                raise ValueError(
                    f"Segment {index} is not mono PCM16 at {SAMPLE_RATE} Hz: {params}."
                )
            frames.append(audio.readframes(audio.getnframes()))
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(
            (b"\x00\x00" * round(SAMPLE_RATE * pause_ms / 1000)).join(frames)
        )
    return buffer.getvalue()


def _load_env() -> None:
    """Load the nearest .env file; variables already set in the shell take precedence."""
    here = Path(__file__).resolve()
    for directory in (here.parent, *here.parents):
        if (directory / ".env").is_file():
            load_dotenv(directory / ".env", override=False)
            return


def is_audible(pcm: bytes) -> bool:
    """Return True if a PCM16 chunk peaks at or above SILENCE_PEAK."""
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    return bool(samples) and max(abs(sample) for sample in samples) >= SILENCE_PEAK


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1000.0


def env_float(name: str, default: float) -> float:
    """Read a numeric .env setting; an invalid value raises an error that names the variable."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from None


class DeepgramDeepLElevenLabsCascadeCandidate(Candidate):
    name = "cascade_deepgram_deepl_elevenlabs"
    provider = "deepgram+deepl+elevenlabs"
    architecture = "cascade"

    def __init__(
        self,
        *,
        warm_up: bool = True,
        smart_format: bool = True,
        tts_timeout_seconds: float = 10.0,
        tts_speed: float | None = None,
        segment_pause_ms: float | None = None,
        endpointing_ms: float | None = None,
    ) -> None:
        _load_env()
        self.warm_up = warm_up
        self.smart_format = smart_format
        self.tts_timeout_seconds = tts_timeout_seconds
        # Optional .env settings: ELEVENLABS_SPEED (0.7-1.2) and CASCADE_SEGMENT_PAUSE_MS.
        self.tts_speed = validate_speed(
            tts_speed if tts_speed is not None else env_float("ELEVENLABS_SPEED", 1.0)
        )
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
        # Optional .env setting DEEPGRAM_ENDPOINTING_MS (whole ms, default 300).
        endpointing = (
            endpointing_ms
            if endpointing_ms is not None
            else env_float("DEEPGRAM_ENDPOINTING_MS", DEFAULT_ENDPOINTING_MS)
        )
        if (
            not math.isfinite(endpointing)
            or endpointing != int(endpointing)
            or endpointing <= 0
        ):
            raise ValueError("Endpointing must be a positive whole number of ms.")
        self.endpointing_ms = int(endpointing)
        self.price_config = load_price_config(self.name)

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
        deepl_target = "EN-US" if target_code == "en" else target_code.upper()

        stt_segments: list[STTSegment] = []
        audio_segments: list[bytes] = []
        audio_timings: list[dict[str, object]] = []
        skipped_segments: list[dict[str, object]] = []
        first_chunk_at: float | None = None
        first_audible_chunk_at: float | None = None
        last_audible_chunk_at: float | None = None
        first_segment_at: float | None = None
        last_segment_at: float | None = None
        playback_end = 0.0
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
            nonlocal \
                first_segment_at, \
                last_segment_at, \
                playback_end, \
                tts_characters, \
                tts_audio_seconds
            now = time.perf_counter() - started_at
            if first_segment_at is None:
                first_segment_at = now
            # Same clock as Deepgram's audio_finished_at_seconds (relative to started_at).
            last_segment_at = max(last_segment_at or 0.0, segment.completed_at_seconds)
            with wave.open(BytesIO(segment.audio), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            # Simulated playback: a segment starts when it has arrived and the previous
            # one (plus the configured pause) has finished, as in the Google cascade.
            pause = self.segment_pause_ms / 1000.0 if audio_segments else 0.0
            playback_end = max(playback_end + pause, now) + duration
            audio_segments.append(segment.audio)
            tts_characters += len(segment.source.text)
            tts_audio_seconds += duration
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

        stt_provider = DeepgramSTTProvider(
            smart_format=self.smart_format, endpointing_ms=self.endpointing_ms
        )
        preparation_started = time.perf_counter()
        with ExitStack() as resources:
            # Create TTS first so unsupported languages fail before any API call.
            tts_provider = ElevenLabsTTSProvider(
                target_language=target_code,
                timeout_seconds=self.tts_timeout_seconds,
                speed=self.tts_speed,
            )
            resources.callback(tts_provider.close)
            translation_provider = DeepLTranslationProvider()
            resources.callback(translation_provider.close)
            # Open the DeepL and ElevenLabs connections before the measurement starts.
            if self.warm_up:
                translation_provider.warm_up()
                tts_provider.warm_up()
            started_at = time.perf_counter()
            translated_segments = run_cascade(
                audio_path,
                stt_provider=stt_provider,
                translation_provider=translation_provider,
                source_language=source_code.upper(),
                target_language=deepl_target,
                tts_provider=tts_provider,
                on_audio=receive_audio,
                on_audio_chunk=receive_chunk,
                on_segment=stt_segments.append,
                on_skipped_segment=skip,
                started_at=started_at,
            )
        finished_at = time.perf_counter()

        metadata = stt_provider.metadata
        if metadata is None:
            raise RuntimeError("Deepgram did not provide session metadata.")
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
        # End of input to the first audible output and to the end of simulated playback.
        turn_gap_ms = (
            _ms(first_audible_chunk_at - input_end)
            if first_audible_chunk_at is not None and input_end is not None
            else None
        )
        tail_latency_ms = (
            _ms(playback_end - input_end)
            if audio_segments and input_end is not None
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
            segment.text.strip()
            for segment in stt_segments
            if segment.is_final and segment.text.strip()
        )
        translated_transcript = " ".join(
            segment.text.strip()
            for segment in translated_segments
            if segment.text.strip()
        )

        # Usage per stage as billed by the providers: audio sent to STT, characters
        # sent to translation (including segments skipped afterwards) and to TTS.
        usage = {
            "stt": {"audio_seconds": metadata.audio_duration_seconds},
            "mt": {
                "characters": sum(
                    len(segment.text)
                    for segment in stt_segments
                    if segment.is_final and segment.text.strip()
                )
            },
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
            model=f"{STT_MODEL_ID} + deepl + {TTS_MODEL_ID}",
            input_audio_duration_s=metadata.audio_duration_seconds,
            output_audio_duration_s=output_duration_s,
            output_sample_rate=SAMPLE_RATE if translated_audio is not None else None,
            cost_usd=total_usd(costs) if costs else None,
            metadata={
                "ttfa_basis": "input_send_start_to_first_non_silent_tts_chunk",
                "silence_peak": SILENCE_PEAK,
                "time_to_first_chunk_ms": _ms(since_input(first_chunk_at)),
                "time_to_first_complete_segment_ms": _ms(since_input(first_segment_at)),
                "turn_gap_ms": turn_gap_ms,
                "completion_lag_ms": completion_lag_ms,
                "tail_latency_ms": tail_latency_ms,
                "setup_ms": (started_at - preparation_started) * 1000.0,
                "total_including_setup_ms": (finished_at - preparation_started)
                * 1000.0,
                "warm_up_enabled": self.warm_up,
                "tts_speed": self.tts_speed,
                "tts_voice": tts_provider.voice_id,
                "segment_pause_ms": self.segment_pause_ms,
                "endpointing_ms": self.endpointing_ms,
                "deepl_target_language": deepl_target,
                "requested_source_language": source_language,
                "requested_target_language": target_language,
                "service_target_language": target_code,
                "synthesized_segments": len(audio_segments),
                "translated_segments": len(translated_segments),
                "skipped_segments": skipped_segments,
                # Per-segment times in ms; *_at_ms values are relative to the measurement start.
                "input_started_at_ms": _ms(input_start),
                "segments": segment_metrics_ms(translated_segments),
                "audio_segments": audio_timings,
                "deepgram_request_id": metadata.request_id,
                "usage": usage,
                "costs": costs,
            },
        )
