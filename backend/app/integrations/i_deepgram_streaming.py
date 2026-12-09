"""Deepgram Nova-3 streaming STT.

Sends paced WAV chunks and receives interim/final transcripts over WebSocket."""

import json
import os
import re
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

import websocket
import numpy as np

from app.core.models import STTSegment


DEEPGRAM_URL = "wss://api.deepgram.com/v1/listen"
CHUNK_MS = 100
RECEIVE_TIMEOUT = 20


def to_mono(pcm_data: bytes, channels: int) -> bytes:
    """Convert stereo PCM16 to mono when needed."""
    if channels == 1:
        return pcm_data

    if channels != 2 or len(pcm_data) % 4:
        raise ValueError("Expected complete stereo PCM16 frames.")
    samples = np.frombuffer(pcm_data, dtype="<i2").reshape(-1, 2).astype(np.int32)
    mono = (samples[:, 0] + samples[:, 1]) // 2
    return mono.astype("<i2").tobytes()


@dataclass
class DeepgramStreamMetadata:
    """Metadata for one Deepgram streaming session."""

    original_channels: int
    sample_rate: int
    audio_duration_seconds: float
    chunks_sent: int = 0
    audio_finished_at_seconds: float | None = None
    request_id: str | None = None
    audio_started_at_seconds: float | None = None


def normalize_language(language: str) -> str:
    """Normalize language codes; the provider validates language support."""
    code = language.strip().replace("_", "-").lower()
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2})?", code):
        raise ValueError("Expected a language code such as de, ru or en-US.")
    return code


class DeepgramStreamingProvider:
    """Stream WAV audio with an explicit language and cooperative cancellation."""

    name = "deepgram"

    def __init__(self, *, smart_format: bool = True) -> None:
        self.smart_format = smart_format
        self.metadata: DeepgramStreamMetadata | None = None

    def stream(
        self,
        audio_path: Path,
        on_segment: Callable[[STTSegment], None],
        *,
        started_at: float,
        source_language: str,
        cancel_event: threading.Event,
    ) -> None:
        self.metadata = None
        language = normalize_language(source_language)
        if cancel_event.is_set():
            return

        api_key = (os.getenv("DEEPGRAM_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError('Missing environment variable: DEEPGRAM_API_KEY')

        path = Path(audio_path)

        with wave.open(str(path), "rb") as audio:
            channels = audio.getnchannels()
            sample_rate = audio.getframerate()
            sample_width = audio.getsampwidth()
            compression = audio.getcomptype()
            duration = audio.getnframes() / sample_rate

        if compression != "NONE" or sample_width != 2:
            raise ValueError(
                'Only uncompressed PCM16 WAV is supported.'
            )

        if channels not in (1, 2):
            raise ValueError(
                'The WAV file must be mono or stereo.'
            )

        metadata = DeepgramStreamMetadata(
            original_channels=channels,
            sample_rate=sample_rate,
            audio_duration_seconds=duration,
        )
        self.metadata = metadata

        parameters = urlencode({
            "model": "nova-3",
            "language": language,
            "encoding": "linear16",
            "sample_rate": sample_rate,
            "channels": 1,
            "interim_results": "true",
            "endpointing": 300,
            # Formatting affects WER/entity evaluation; keep references consistent.
            "smart_format": str(self.smart_format).lower(),
        })

        ws = websocket.create_connection(
            f"{DEEPGRAM_URL}?{parameters}",
            header=[f"Authorization: Token {api_key}"],
            timeout=10,
        )

        stop = threading.Event()
        sender_done = threading.Event()
        sender_errors: list[Exception] = []
        sender_finished_at = 0.0

        def send_audio() -> None:
            nonlocal sender_finished_at

            try:
                with wave.open(str(path), "rb") as audio:
                    frames_per_chunk = max(
                        1,
                        round(sample_rate * CHUNK_MS / 1000),
                    )
                    frames_sent = 0
                    send_started = time.perf_counter()
                    metadata.audio_started_at_seconds = send_started - started_at

                    while not stop.is_set() and not cancel_event.is_set():
                        raw_chunk = audio.readframes(frames_per_chunk)

                        if not raw_chunk:
                            break

                        frames_sent += len(raw_chunk) // (
                            channels * sample_width
                        )
                        deadline = (
                            send_started + frames_sent / sample_rate
                        )
                        delay = max(
                            0.0,
                            deadline - time.perf_counter(),
                        )

                        if stop.wait(delay) or cancel_event.is_set():
                            return

                        ws.send_binary(to_mono(raw_chunk, channels))
                        metadata.chunks_sent += 1

                if not stop.is_set() and not cancel_event.is_set():
                    metadata.audio_finished_at_seconds = (
                        time.perf_counter() - started_at
                    )
                    ws.send(json.dumps({"type": "CloseStream"}))

            except Exception as error:
                sender_errors.append(error)
                stop.set()

            finally:
                sender_finished_at = time.monotonic()
                sender_done.set()

        sender = threading.Thread(
            target=send_audio,
            name="deepgram-audio-sender",
        )

        try:
            ws.settimeout(1.0)
            sender.start()

            next_segment_id = 1

            while True:
                if cancel_event.is_set():
                    break
                if sender_errors:
                    raise RuntimeError(
                        'Audio transmission failed.'
                    ) from sender_errors[0]

                if (
                    sender_done.is_set()
                    and time.monotonic() - sender_finished_at
                    > RECEIVE_TIMEOUT
                ):
                    raise TimeoutError(
                        'Deepgram did not finish the streaming session in time.'
                    )

                try:
                    message = ws.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                except websocket.WebSocketConnectionClosedException:
                    message = ""

                if not message:
                    # CloseStream may be answered
                    # before the sender signals completion.
                    if not sender_done.wait(timeout=1.0):
                        raise RuntimeError(
                            'WebSocket closed during audio transmission.'
                        )

                    if sender_errors:
                        raise RuntimeError(
                            'Audio transmission failed.'
                        ) from sender_errors[0]

                    break

                event = json.loads(message)

                if event.get("type") == "Metadata":
                    metadata.request_id = event.get("request_id")
                    continue

                if event.get("type") == "Error":
                    raise RuntimeError(
                        'Deepgram reported an error: '
                        + str(event.get("description", 'Unknown'))
                    )

                if event.get("type") != "Results":
                    continue

                alternatives = event.get("channel", {}).get(
                    "alternatives", []
                )
                if not alternatives:
                    continue

                text = alternatives[0].get("transcript", "").strip()
                if not text:
                    continue

                is_final = bool(event.get("is_final", False))

                segment = STTSegment(
                    segment_id=next_segment_id,
                    text=text,
                    is_final=is_final,
                    start_seconds=event.get("start"),
                    duration_seconds=event.get("duration"),
                    received_at_seconds=(
                        time.perf_counter() - started_at
                    ),
                    speech_final=bool(
                        event.get("speech_final", False)
                    ),
                )

                on_segment(segment)

                if is_final:
                    next_segment_id += 1

        finally:
            stop.set()

            try:
                ws.close()
            finally:
                if sender.ident is not None:
                    sender.join()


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
    """Compatibility entry point; orchestration lives in app.benchmark.

    New callers should import app.benchmark.streaming_deepgram_deepl instead.
    """
    from app.benchmark.streaming_deepgram_deepl import transcribe_streaming as run
    return run(audio_path, output_path, target_lang=target_lang,
               source_lang=source_lang, smart_format=smart_format, enable_tts=enable_tts,
               warm_up=warm_up, tts_timeout_seconds=tts_timeout_seconds)


def main():
    """Preserve the previous module CLI while moving orchestration."""
    from app.benchmark.streaming_deepgram_deepl import main as run
    run()


if __name__ == "__main__":
    main()
