"""Provider-independent streaming cascade for STT, translation and TTS."""

import time
from collections.abc import Callable
from queue import Queue
from pathlib import Path
from threading import Event, Thread

from app.core.interfaces import (
    StreamingSTTProvider,
    TranslationProvider,
    TTSProvider,
)
from app.core.models import (
    STTSegment,
    SynthesizedSegment,
    TranslatedSegment,
)


def run_streaming_cascade(
    audio_path: Path,
    *,
    stt_provider: StreamingSTTProvider,
    translation_provider: TranslationProvider,
    source_language: str,
    target_language: str,
    tts_provider: TTSProvider | None = None,
    on_audio: Callable[[SynthesizedSegment], None] | None = None,
    on_segment: Callable[[STTSegment], None] | None = None,
    started_at: float | None = None,
) -> list[TranslatedSegment]:
    """Translate finalized segments in reception order with optional TTS.

    One worker handles translation and optional synthesis; STT remains
    independent. Separate TTS workers belong to the subsequent TTS story.
    The explicit source language is passed to STT and translation.

    on_segment runs on the STT reception path, on_audio on the worker.
    Keep callbacks short. started_at is the common perf_counter origin.
    Queue wait measures enqueue to translation start, separately from API time.

    After an STT or worker error, skip pending work. In-flight synchronous
    provider requests can finish; use provider timeouts to bound them.
    A worker error signals cancellation to the STT transport. Already emitted
    callback results remain available. Join the worker before returning/raising.
    """

    if tts_provider is not None and on_audio is None:
        raise ValueError(
            'TTS requires an on_audio callback.'
        )

    if tts_provider is None and on_audio is not None:
        raise ValueError(
            'An on_audio callback requires a TTS provider.'
        )

    cascade_started_at = (
        time.perf_counter() if started_at is None else started_at
    )

    segments: Queue[tuple[STTSegment, float] | None] = Queue()
    failed = Event()
    results: list[TranslatedSegment] = []
    processing_errors: list[Exception] = []

    def receive_segment(segment: STTSegment) -> None:
        if on_segment is not None:
            on_segment(segment)

        # Translate stable segments immediately to reduce waiting. Deepgram's
        # speech_final marks a detected pause; waiting until then preserves more
        # utterance context but increases latency. Partial sentences are intentional.
        if segment.is_final and segment.text.strip() and not failed.is_set():
            segments.put((segment, time.perf_counter()))

    def process_segments() -> None:
        while True:
            queued = segments.get()

            try:
                if queued is None:
                    return

                # Skip pending work after a failure.
                # Drain the queue until the end marker.
                if failed.is_set():
                    continue

                segment, queued_at = queued

                translation_started = time.perf_counter()

                translated_text = translation_provider.translate(
                    segment.text,
                    source_language=source_language,
                    target_language=target_language,
                )

                translation_finished = time.perf_counter()

                if not translated_text.strip():
                    raise ValueError(
                        'Empty translation for segment '
                        f"{segment.segment_id}."
                    )

                translated_segment = TranslatedSegment(
                    source=segment,
                    queue_wait_seconds=translation_started - queued_at,
                    text=translated_text,
                    provider=translation_provider.name,
                    translation_seconds=(
                        translation_finished - translation_started
                    ),
                    completed_at_seconds=(
                        translation_finished - cascade_started_at
                    ),
                )
                results.append(translated_segment)

                if tts_provider is not None and on_audio is not None and not failed.is_set():
                    synthesis_started = time.perf_counter()

                    audio = tts_provider.synthesize(translated_text)

                    synthesis_finished = time.perf_counter()

                    if not audio:
                        raise ValueError(
                            'Empty TTS output for segment '
                            f"{segment.segment_id}."
                        )

                    on_audio(
                        SynthesizedSegment(
                            source=translated_segment,
                            audio=audio,
                            audio_format=tts_provider.audio_format,
                            provider=tts_provider.name,
                            synthesis_seconds=(
                                synthesis_finished - synthesis_started
                            ),
                            completed_at_seconds=(
                                synthesis_finished - cascade_started_at
                            ),
                        )
                    )

            except Exception as error:
                processing_errors.append(error)
                failed.set()

            finally:
                segments.task_done()

    worker = Thread(
        target=process_segments,
        name="streaming-cascade-worker",
    )
    worker.start()

    try:
        stt_provider.stream(
            Path(audio_path),
            source_language=source_language,
            cancel_event=failed,
            on_segment=receive_segment,
            started_at=cascade_started_at,
        )
    except Exception:
        failed.set()
        raise
    finally:
        # The end marker follows all received segments.
        # Join the worker after STT failure; queued work is skipped.
        segments.put(None)
        worker.join()

    if processing_errors:
        raise RuntimeError(
            'Streaming cascade processing failed.'
        ) from processing_errors[0]

    return results
