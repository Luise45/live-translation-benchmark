"""Compose streaming Deepgram and DeepL; keep API transport in integrations."""

import argparse
import json
import os
from uuid import uuid4
from pathlib import Path
import time
import wave

import websocket

from app.benchmark.streaming_cascade import run_streaming_cascade
from app.benchmark.streaming_evaluation import segment_metrics_ms
from app.core.models import STTSegment, SynthesizedSegment
from app.integrations.i_deepgram_streaming import (
    CHUNK_MS, DeepgramStreamingProvider, normalize_language,
)
from app.integrations.i_deepl import DeepLTranslationProvider
from app.integrations.i_elevenlabs import ElevenLabsTTSProvider


def transcribe_streaming(
    audio_path: str,
    output_path: str = "results/streaming/deepgram_stt.json",
    target_lang: str = "EN-US",
    enable_tts: bool = False,
    *,
    source_lang: str = "DE",
    smart_format: bool = True,
) -> dict:
    """Run the Deepgram-DeepL cascade and persist its result."""

    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    # Validate TTS configuration before any provider request.
    if enable_tts:
        for variable in ("ELEVEN_API_KEY", "VOICE_ID"):
            if not (os.getenv(variable) or "").strip():
                raise RuntimeError(f"Missing environment variable: {variable}")

    source_code = normalize_language(source_lang)
    target_code = normalize_language(target_lang)
    source_for_providers = source_code.upper()
    deepl_target = "EN-US" if target_code == "en" else target_code.upper()
    stt_provider = DeepgramStreamingProvider(smart_format=smart_format)
    tts_provider = ElevenLabsTTSProvider() if enable_tts else None
    target = Path(output_path)
    # Use a unique directory so repeated runs do not overwrite segment files.
    audio_dir = (
        target.parent / f"{target.stem}_audio_{uuid4().hex}"
        if enable_tts else None
    )
    audio_results: list[dict] = []
    received_segments: list[STTSegment] = []
    started_at = time.perf_counter()
    translation_provider = DeepLTranslationProvider()

    def save_audio(segment: SynthesizedSegment) -> None:
        """Save each completed segment directly in the TTS worker."""

        if audio_dir is None:
            raise RuntimeError("No audio output directory configured.")

        available_at = time.perf_counter() - started_at
        sequence = len(audio_results) + 1
        segment_id = segment.source.source.segment_id

        audio_dir.mkdir(parents=True, exist_ok=True)
        audio_file = audio_dir / f"segment_{sequence:06d}.mp3"
        audio_file.write_bytes(segment.audio)

        audio_results.append({
            "sequence": sequence,
            "segment_id": segment_id,
            "translated_text": segment.source.text,
            "provider": segment.provider,
            "audio_format": segment.audio_format,
            "audio_path": str(audio_file),
            "synthesis_seconds": round(
                segment.synthesis_seconds, 3
            ),
            "completed_at_seconds": round(
                segment.completed_at_seconds, 3
            ),
            "available_at_seconds": round(available_at, 3),
            "saved_at_seconds": round(
                time.perf_counter() - started_at, 3
            ),
        })

        print(f"[AUDIO] Segment {segment_id}: {audio_file}")

    try:
        translated_segments = run_streaming_cascade(
            path,
            stt_provider=stt_provider,
            translation_provider=translation_provider,
            source_language=source_for_providers,
            target_language=deepl_target,
            tts_provider=tts_provider,
            on_audio=save_audio if enable_tts else None,
            on_segment=received_segments.append,
            started_at=started_at,
        )
    finally:
        translation_provider.close()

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

    # Preserve existing JSON fields for callers; new metadata is additive.
    interim_results = [
        {
            "text": segment.text,
            "received_at_seconds": round(
                segment.received_at_seconds, 3
            ),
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
            "received_at_seconds": round(
                segment.received_at_seconds, 3
            ),
        }
        for segment in final_segments
    ]

    translation_results = [
        {
            "segment_id": segment.source.segment_id,
            "original_text": segment.source.text,
            "translated_text": segment.text,
            "queue_wait_seconds": round(segment.queue_wait_seconds, 3),
            "translation_seconds": round(
                segment.translation_seconds, 3
            ),
            "completed_at_seconds": round(
                segment.completed_at_seconds, 3
            ),
        }
        for segment in translated_segments
    ]

    transcript = " ".join(
        segment.text for segment in final_segments
    )

    audio_finished_at = metadata.audio_finished_at_seconds

    total_seconds = time.perf_counter() - started_at
    result = {
        "input_audio": str(path),
        "provider": stt_provider.name,
        "model": "nova-3",
        "language": source_code,
        "smart_format": smart_format,
        "original_channels": metadata.original_channels,
        "stream_channels": 1,
        "sample_rate": metadata.sample_rate,
        "audio_duration_seconds": round(
            metadata.audio_duration_seconds, 3
        ),
        "audio_finished_at_seconds": (
            round(audio_finished_at, 3)
            if audio_finished_at is not None
            else None
        ),
        "chunk_ms": CHUNK_MS,
        "chunks_sent": metadata.chunks_sent,
        "interim_results": interim_results,
        "final_results": final_results,
        "transcript": transcript,
        "translation_provider": translation_provider.name,
        "target_language": deepl_target,
        "requested_target_language": target_lang,
        "time_basis": "seconds_since_run_start_including_connection_setup",
        "translation_initialization": "client_created_before_segment_processing; first_request_connection_cost_included",
        "translation_results": translation_results,
        "metrics_ms": {
            "total_processing_ms": total_seconds * 1000,
            "audio_finished_at_ms": audio_finished_at * 1000 if audio_finished_at is not None else None,
            "segments": segment_metrics_ms(translated_segments),
        },
        "translated_segments": len(translation_results),
        "total_elapsed_seconds": round(
            total_seconds, 3
        ),
        "request_id": metadata.request_id,
    }

    if enable_tts:
        result.update({
            "tts_provider": tts_provider.name,
            "audio_results": audio_results,
            "synthesized_segments": len(audio_results),
            "time_to_first_audio_seconds": (
                audio_results[0]["available_at_seconds"]
                if audio_results
                else None
            ),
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
        default="EN-US",
        help='DeepL target language, e.g. EN-US, FR or ES',
    )
    parser.add_argument("--source-lang", default="DE", help="Source language, e.g. de, es, ru")
    parser.add_argument("--no-smart-format", action="store_true",
                        help="Disable transcript formatting for controlled evaluation")
    parser.add_argument("--tts", action="store_true",
                        help="Synthesize translated segments with ElevenLabs")
    args = parser.parse_args()

    try:
        transcribe_streaming(
            args.audio,
            args.output,
            target_lang=args.target_lang,
            source_lang=args.source_lang,
            smart_format=not args.no_smart_format,
            enable_tts=args.tts,
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        TimeoutError,
        wave.Error,
        websocket.WebSocketException,
    ) as error:
        parser.exit(1, f"Streaming failed: {error}\n")


if __name__ == "__main__":
    main()