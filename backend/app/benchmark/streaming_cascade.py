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
    """Process finalized segments with independent translation and TTS workers.

    Both queues preserve reception order. STT receives the explicit source
    language and the shared cancellation event. Translation queue wait is
    measured separately from provider time.

    Keep callbacks short: on_segment runs in STT, on_audio in the TTS worker.
    After a failure, skip pending work; in-flight requests may finish.
    Provider timeouts must bound requests. Join both workers before returning.
    Already emitted audio remains available to the caller.
    """

    if tts_provider is not None and on_audio is None:
        raise ValueError(
            "TTS requires an on_audio callback."
        )

    if tts_provider is None and on_audio is not None:
        raise ValueError(
            "An on_audio callback requires a TTS provider."
        )

    cascade_started_at = (
        time.perf_counter() if started_at is None else started_at
    )

    stt_segments: Queue[tuple[STTSegment, float] | None] = Queue()
    translated_segments: Queue[TranslatedSegment | None] = Queue()
    processing_errors: Queue[Exception] = Queue()
    failed = Event()

    results: list[TranslatedSegment] = []

    def record_error(error: Exception) -> None:
        processing_errors.put(error)
        failed.set()

    def receive_segment(segment: STTSegment) -> None:
        if on_segment is not None:
            on_segment(segment)

        # Translate stable segments immediately to reduce waiting. Deepgram's
        # speech_final marks a detected pause; waiting preserves more utterance
        # context but increases latency. Partial sentences are intentional.
        if (
            segment.is_final
            and segment.text.strip()
            and not failed.is_set()
        ):
            stt_segments.put((segment, time.perf_counter()))

    def translate_segments() -> None:
        try:
            while True:
                queued = stt_segments.get()

                if queued is None:
                    return

                if failed.is_set():
                    continue

                segment, queued_at = queued

                try:
                    translation_started = time.perf_counter()

                    text = translation_provider.translate(
                        segment.text,
                        source_language=source_language,
                        target_language=target_language,
                    )

                    translation_finished = time.perf_counter()

                    if not text.strip():
                        raise ValueError(
                            "Empty translation for segment "
                            f"{segment.segment_id}."
                        )

                    translated = TranslatedSegment(
                        source=segment,
                        queue_wait_seconds=translation_started - queued_at,
                        text=text,
                        provider=translation_provider.name,
                        translation_seconds=(
                            translation_finished - translation_started
                        ),
                        completed_at_seconds=(
                            translation_finished - cascade_started_at
                        ),
                    )

                    results.append(translated)

                    if tts_provider is not None and not failed.is_set():
                        translated_segments.put(translated)

                except Exception as error:
                    record_error(error)

        finally:
            # Signal the end of TTS input after the final translation.
            if tts_provider is not None:
                translated_segments.put(None)

    def synthesize_segments() -> None:
        if tts_provider is None or on_audio is None:
            return

        while True:
            segment = translated_segments.get()

            if segment is None:
                return

            if failed.is_set():
                continue

            try:
                synthesis_started = time.perf_counter()

                audio = tts_provider.synthesize(segment.text)

                synthesis_finished = time.perf_counter()

                if not audio:
                    raise ValueError(
                        "Empty TTS output for segment "
                        f"{segment.source.segment_id}."
                    )

                on_audio(
                    SynthesizedSegment(
                        source=segment,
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
                record_error(error)

    translation_worker = Thread(
        target=translate_segments,
        name="streaming-translation",
    )

    tts_worker = (
        Thread(
            target=synthesize_segments,
            name="streaming-tts",
        )
        if tts_provider is not None
        else None
    )

    if tts_worker is not None:
        tts_worker.start()

    try:
        translation_worker.start()
    except Exception:
        # Do not leave a waiting TTS thread behind if startup fails.
        if tts_worker is not None:
            translated_segments.put(None)
            tts_worker.join()
        raise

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
        stt_segments.put(None)
        translation_worker.join()

        if tts_worker is not None:
            tts_worker.join()

    if not processing_errors.empty():
        raise RuntimeError(
            "Streaming cascade processing failed."
        ) from processing_errors.get()

    return results
