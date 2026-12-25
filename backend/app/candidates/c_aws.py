"""translate one WAV file with Amazon Transcribe, Translate, Polly"""

import os
import time
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from struct import iter_unpack

from dotenv import load_dotenv

from app.benchmark.cascade_metrics import segment_metrics_ms
from app.benchmark.cascade_pipeline import run_cascade
from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.core.audio_polly import pcm_to_wav
from app.core.interfaces import Candidate
from app.core.models import CandidateResult, SynthesizedSegment, TranslatedSegment
from app.integrations.i_aws import (
    AWSPollyProvider,
    AWSTranscribeProvider,
    AWSTranslationProvider,
    transcribe_language_code,
    translate_language_code,
)

# match existing cascades: a quiet chunk is not the first audible output
SILENCE_PEAK = 200


def _ms(seconds: float | None, *, since: float = 0.0) -> float | None:
    return None if seconds is None else (seconds - since) * 1000


@dataclass
class _PollyOutput:
    """collect PCM and timings for one run, not for the lifetime of the candidate"""

    started_at: float
    pcm: bytearray = field(default_factory=bytearray)
    first_chunk_at: float | None = None
    first_audible_at: float | None = None
    last_chunk_at: float | None = None
    segments: list[dict[str, object]] = field(default_factory=list)

    def receive_chunk(self, _segment: TranslatedSegment, chunk: bytes) -> None:
        received_at = time.perf_counter() - self.started_at
        if self.first_chunk_at is None:
            self.first_chunk_at = received_at
        if self.first_audible_at is None and any(
            abs(sample) >= SILENCE_PEAK for (sample,) in iter_unpack("<h", chunk)
        ):
            self.first_audible_at = received_at
        self.last_chunk_at = received_at
        self.pcm.extend(chunk)

    def receive_segment(self, segment: SynthesizedSegment) -> None:
        self.segments.append(
            {
                "segment_id": segment.source.source.segment_id,
                "queue_wait_ms": _ms(segment.queue_wait_seconds),
                "synthesis_ms": _ms(segment.synthesis_seconds),
                "completed_at_ms": _ms(segment.completed_at_seconds),
            }
        )


class AWSCascadeCandidate(Candidate):
    name = "cascade_aws"
    provider = "aws+aws+aws"
    architecture = "cascade"

    def __init__(self, *, region: str | None = None) -> None:
        self.region = region
        self.price_config = load_price_config(self.name)

    def _calculate_stage_costs(
        self, usage: dict, *, region: str, polly_engine: str
    ) -> dict | None:
        """Select rates for this run without changing the saved price configuration."""
        if self.price_config is None:
            return None

        config = deepcopy(self.price_config)
        stt = config["stages"]["stt"]
        tts = config["stages"]["tts"]
        stt["unit_price"] = stt["region_unit_prices"].get(region)
        tts["unit_price"] = tts["engine_unit_prices"].get(polly_engine)
        return calculate_costs(usage, config)

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # check language pair before opening any AWS clients
        stt_language = transcribe_language_code(source_language)
        mt_source = translate_language_code(source_language)
        mt_target = translate_language_code(target_language)

        region = self.region
        if region is None:
            load_dotenv(override=False)
            region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or ""
        region = region.strip()
        if not region:
            raise RuntimeError(
                "Set AWS_REGION or AWS_DEFAULT_REGION to run the AWS cascade."
            )

        stt = AWSTranscribeProvider(region=region)
        with ExitStack() as clients:
            tts = AWSPollyProvider(region=region, target_language=target_language)
            clients.callback(tts.close)
            mt = AWSTranslationProvider(region=region)
            clients.callback(mt.close)

            output = _PollyOutput(started_at=time.perf_counter())
            translated = run_cascade(
                audio_path,
                stt_provider=stt,
                translation_provider=mt,
                tts_provider=tts,
                source_language=source_language,
                target_language=target_language,
                on_audio_chunk=output.receive_chunk,
                on_audio=output.receive_segment,
                started_at=output.started_at,
            )
            finished_at = time.perf_counter()

        session = stt.metadata
        if session is None or session.audio_started_at_seconds is None:
            raise RuntimeError("Amazon Transcribe did not report the audio start time.")
        if not translated:
            raise ValueError("The AWS cascade produced no translated speech segments.")
        if not output.pcm or len(output.segments) != len(translated):
            raise RuntimeError(
                "Amazon Polly did not return audio for every translated segment."
            )

        input_start = session.audio_started_at_seconds
        # polly returns mono PCM16: two bytes per sample
        duration = len(output.pcm) / (2 * tts.sample_rate)
        usage = {
            "stt": {"audio_seconds": session.audio_duration_seconds},
            "mt": {"characters": mt.request_characters},
            "tts": {
                "characters": tts.request_characters,
                "audio_seconds": duration,
            },
        }
        costs = self._calculate_stage_costs(
            usage, region=region, polly_engine=tts.voice.engine
        )

        return CandidateResult(
            candidate=self.name,
            provider=self.provider,
            architecture=self.architecture,
            model=f"{stt.name} + {mt.name} + {tts.name} ({tts.voice.voice_id})",
            source_language=source_language,
            target_language=target_language,
            source_transcript=" ".join(item.source.text for item in translated),
            translated_transcript=" ".join(item.text for item in translated),
            translated_audio=pcm_to_wav(bytes(output.pcm), tts.sample_rate),
            input_audio_duration_s=session.audio_duration_seconds,
            output_audio_duration_s=duration,
            output_sample_rate=tts.sample_rate,
            time_to_first_audio_ms=_ms(output.first_audible_at, since=input_start),
            total_processing_time_ms=(finished_at - output.started_at) * 1000,
            cost_usd=total_usd(costs) if costs is not None else None,
            metadata={
                "region": region,
                "stt_language": stt_language,
                "mt_source_language": mt_source,
                "mt_target_language": mt_target,
                "tts_voice": tts.voice.voice_id,
                "tts_engine": tts.voice.engine,
                "tts_streaming": True,
                "ttfa_basis": "input_send_start_to_first_non_silent_tts_chunk",
                "silence_peak": SILENCE_PEAK,
                "input_started_at_ms": _ms(input_start),
                "input_finished_at_ms": _ms(session.audio_finished_at_seconds),
                "time_to_first_chunk_ms": _ms(output.first_chunk_at, since=input_start),
                "first_audible_audio_at_ms": _ms(output.first_audible_at),
                "last_output_audio_at_ms": _ms(output.last_chunk_at),
                "segments": segment_metrics_ms(translated),
                "audio_segments": output.segments,
                "usage": usage,
                "costs": costs,
            },
        )
