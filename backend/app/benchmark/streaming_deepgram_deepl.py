"""Compose streaming STT, translation and optional TTS; persist their outputs."""

import argparse
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path
import time
import wave

import websocket
import requests
import deepl
from dotenv import load_dotenv

from app.benchmark.streaming_cascade import run_streaming_cascade
from app.benchmark.streaming_evaluation import segment_metrics_ms
from app.core.models import STTSegment, SynthesizedSegment
from app.integrations.i_deepgram_streaming import (
    CHUNK_MS, DeepgramStreamingProvider, normalize_language,
)
from app.integrations.i_deepl import DeepLTranslationProvider
from app.integrations.i_elevenlabs import ElevenLabsTTSProvider


def _load_env() -> None:
    """Load the nearest .env file; variables already set in the shell take precedence."""
    here = Path(__file__).resolve()
    for directory in (here.parent, *here.parents):
        if (directory / ".env").is_file():
            load_dotenv(directory / ".env", override=False)
            return


def transcribe_streaming(
    audio_path: str,
    output_path: str = "results/streaming/deepgram_stt.json",
    *,
    target_lang: str,
    source_lang: str,
    enable_tts: bool = False,
    smart_format: bool = True,
    warm_up: bool = False,
    tts_timeout_seconds: float = 10.0,
) -> dict:
    """Run the cascade with explicit languages and persist text/audio metrics.

    Client initialization and optional DeepL warm-up precede the common clock.
    Total elapsed time includes both; TTFA starts at the input sender's epoch
    and ends when the first complete synthesized segment reaches save_audio.
    """

    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    source_code = normalize_language(source_lang)
    target_code = normalize_language(target_lang)
    source_for_providers = source_code.upper()
    deepl_target = "EN-US" if target_code == "en" else target_code.upper()
    stt_provider = DeepgramStreamingProvider(smart_format=smart_format)
    target = Path(output_path)
    # Use a unique directory so repeated runs do not overwrite segment files.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    audio_dir = (
        target.parent / f"{target.stem}_audio_{timestamp}_{uuid4().hex[:8]}"
        if enable_tts else None
    )
    audio_results: list[dict] = []
    audio_chunks: list[dict] = []
    skipped_segments: list[dict] = []
    received_segments: list[STTSegment] = []

    def receive_audio_chunk(segment, chunk: bytes) -> None:
        audio_chunks.append({
            "segment_id": segment.source.segment_id,
            "sequence": len(audio_chunks) + 1,
            "byte_count": len(chunk),
            "received_at_seconds": time.perf_counter() - started_at,
        })

    def save_audio(segment: SynthesizedSegment) -> None:
        """Save each completed segment directly in the TTS worker."""

        if audio_dir is None:
            raise RuntimeError("No audio output directory configured.")

        available_at = time.perf_counter() - started_at
        sequence = len(audio_results) + 1
        segment_id = segment.source.source.segment_id

        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_file = audio_dir / f"segment_{sequence:06d}.{segment.audio_format}"
        audio_file.write_bytes(segment.audio)

        audio_results.append({
            "sequence": sequence,
            "segment_id": segment_id,
            "translated_text": segment.source.text,
            "provider": segment.provider,
            "audio_format": segment.audio_format,
            "audio_path": str(audio_file),
            "queue_wait_seconds": segment.queue_wait_seconds,
            "synthesis_seconds": segment.synthesis_seconds,
            "completed_at_seconds": segment.completed_at_seconds,
            "available_at_seconds": available_at,
            "saved_at_seconds": time.perf_counter() - started_at,
        })

        print(f"[AUDIO] Segment {segment_id}: {audio_file}")

    preparation_started = time.perf_counter()
    with ExitStack() as resources:
        # Construct TTS first so missing configuration fails before paid calls.
        tts_provider = (
            ElevenLabsTTSProvider(target_language=target_code, timeout_seconds=tts_timeout_seconds)
            if enable_tts else None
        )
        if tts_provider is not None:
            resources.callback(tts_provider.close)
        translation_provider = DeepLTranslationProvider()
        resources.callback(translation_provider.close)
        initialized_at = time.perf_counter()
        if warm_up:
            translation_provider.warm_up()
        started_at = time.perf_counter()
        warm_up_seconds = started_at - initialized_at if warm_up else 0.0
        translated_segments = run_streaming_cascade(
            path,
            stt_provider=stt_provider,
            translation_provider=translation_provider,
            source_language=source_for_providers,
            target_language=deepl_target,
            tts_provider=tts_provider,
            on_audio=save_audio if enable_tts else None,
            on_audio_chunk=receive_audio_chunk if enable_tts else None,
            on_segment=received_segments.append,
            on_skipped_segment=lambda segment, reason: skipped_segments.append({
                "segment_id": segment.segment_id, "reason": reason, "status": "skipped"}),
            started_at=started_at,
        )

    final_segments = [
        segment
        for segment in received_segments
        if segment.is_final
    ]

    if not final_segments:
        raise RuntimeError(
            'No final transcription results received.'
        )

    metadata = stt_provider.metadata
    if metadata is None:
        raise RuntimeError(
            'Deepgram did not provide session metadata.'
        )

    # Keep timestamps at full precision; see time_basis and ttfa_basis below.
    interim_results = [
        {
            "text": segment.text,
            "received_at_seconds": segment.received_at_seconds,
        }
        for segment in received_segments
        if not segment.is_final
    ]

    final_results = [
        {
            "segment_id": segment.segment_id,
            "text": segment.text,
            "start": segment.start_seconds,
            "duration": segment.duration_seconds,
            "speech_final": segment.speech_final,
            "received_at_seconds": segment.received_at_seconds,
        }
        for segment in final_segments
    ]

    translation_results = [
        {
            "segment_id": segment.source.segment_id,
            "original_text": segment.source.text,
            "translated_text": segment.text,
            "queue_wait_seconds": segment.queue_wait_seconds,
            "translation_seconds": segment.translation_seconds,
            "completed_at_seconds": segment.completed_at_seconds,
        }
        for segment in translated_segments
    ]

    transcript = " ".join(
        segment.text for segment in final_segments
    )

    audio_finished_at = metadata.audio_finished_at_seconds

    finished_at = time.perf_counter()
    total_seconds = finished_at - preparation_started
    input_start = metadata.audio_started_at_seconds
    first_available = audio_results[0]["available_at_seconds"] if audio_results else None
    first_audio_latency = (
        first_available - input_start
        if first_available is not None and input_start is not None else None
    )
    result = {
        "input_audio": str(path),
        "provider": stt_provider.name,
        "model": "nova-3",
        "language": source_code,
        "smart_format": smart_format,
        "original_channels": metadata.original_channels,
        "stream_channels": 1,
        "sample_rate": metadata.sample_rate,
        "audio_duration_seconds": metadata.audio_duration_seconds,
        "audio_started_at_seconds": input_start,
        "audio_finished_at_seconds": audio_finished_at,
        "chunk_ms": CHUNK_MS,
        "chunks_sent": metadata.chunks_sent,
        "interim_results": interim_results,
        "final_results": final_results,
        "transcript": transcript,
        "translation_provider": translation_provider.name,
        "target_language": deepl_target,
        "requested_target_language": target_lang,
        "time_basis": "seconds_since_measurement_start_after_client_setup_and_optional_warm_up",
        "ttfa_basis": "input_send_start_to_first_complete_audio_segment",
        "setup_seconds": initialized_at - preparation_started,
        "warm_up_enabled": warm_up,
        "warm_up_seconds": warm_up_seconds,
        "measured_elapsed_seconds": finished_at - started_at,
        "translation_initialization": "usage_request_before_measurement" if warm_up else "client_only; first_request_connection_cost_included",
        "translation_results": translation_results,
        "metrics_ms": {
            "total_processing_ms": total_seconds * 1000,
            "setup_ms": (initialized_at - preparation_started) * 1000,
            "warm_up_ms": warm_up_seconds * 1000,
            "measured_elapsed_ms": (finished_at - started_at) * 1000,
            "time_to_first_audio_ms": first_audio_latency * 1000 if first_audio_latency is not None else None,
            "audio_started_at_ms": input_start * 1000 if input_start is not None else None,
            "audio_segments": [
                {"segment_id": item["segment_id"],
                 "queue_wait_ms": item["queue_wait_seconds"] * 1000 if item["queue_wait_seconds"] is not None else None,
                 "synthesis_ms": item["synthesis_seconds"] * 1000,
                 "completed_at_ms": item["completed_at_seconds"] * 1000,
                 "available_at_ms": item["available_at_seconds"] * 1000,
                 "saved_at_ms": item["saved_at_seconds"] * 1000}
                for item in audio_results
            ],
            "audio_finished_at_ms": audio_finished_at * 1000 if audio_finished_at is not None else None,
            "segments": segment_metrics_ms(translated_segments),
        },
        "translated_segments": len(translation_results),
        "skipped_segments": skipped_segments,
        "total_elapsed_seconds": total_seconds,
        "request_id": metadata.request_id,
    }

    if enable_tts:
        result.update({
            "tts_provider": tts_provider.name,
            "audio_chunks": audio_chunks,
            "audio_chunk_format": "pcm_s16le_24000_mono" if audio_chunks else None,
            "time_to_first_audio_chunk_seconds": (
                audio_chunks[0]["received_at_seconds"] - input_start
                if audio_chunks and input_start is not None else None
            ),
            "audio_results": audio_results,
            "synthesized_segments": len(audio_results),
            "time_to_first_audio_seconds": first_audio_latency,
            "first_audio_available_at_seconds": first_available,
            "tts_timeout_seconds": tts_timeout_seconds,
        })

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print('\n=== STREAMING RESULT ===')
    print('Transcript:', transcript)
    print('Audio duration:', result["audio_duration_seconds"], "s")
    print('Total duration:', result["total_elapsed_seconds"], "s")
    print("JSON:", target)

    return result

def main():
    _load_env()
    parser = argparse.ArgumentParser(
        description="Deepgram Nova-3 Streaming-STT"
    )
    parser.add_argument("audio", help='Path to the input WAV file')
    parser.add_argument(
        "--output",
        default="results/streaming/deepgram_stt.json",
        help='Path to the result JSON file',
    )
    parser.add_argument(
        "--target-lang",
        required=True,
        help='DeepL target language, e.g. EN-US, FR or ES',
    )
    parser.add_argument("--source-lang", required=True, help="Source language, e.g. de, es, ru")
    parser.add_argument("--no-smart-format", action="store_true",
                        help="Disable transcript formatting for controlled evaluation")
    parser.add_argument("--tts", action="store_true",
                        help="Synthesize translated segments with ElevenLabs")
    parser.add_argument("--warm-up", action="store_true",
                        help="Warm the DeepL connection with a usage request before measurement")
    parser.add_argument("--tts-timeout", type=float, default=10.0,
                        help="TTS connection/read inactivity timeout in seconds (default: 10)")
    args = parser.parse_args()

    try:
        transcribe_streaming(
            args.audio,
            args.output,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            smart_format=not args.no_smart_format,
            enable_tts=args.tts,
            warm_up=args.warm_up,
            tts_timeout_seconds=args.tts_timeout,
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        TimeoutError,
        wave.Error,
        websocket.WebSocketException,
        requests.RequestException,
        deepl.DeepLException,
    ) as error:
        parser.exit(1, f"Streaming failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()