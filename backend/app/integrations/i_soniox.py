"""Soniox real-time speech recognition with built-in translation, and Soniox text-to-speech.

Recognition streams paced WAV audio over WebSocket. Soniox returns the original
transcript and its translation as tokens; at every detected endpoint (<end> token)
one translated segment is delivered. The original text of each segment is kept.
Speech output synthesizes one stream per segment over a second WebSocket.
"""

import base64
import json
import os
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import websocket

from app.core.models import STTSegment
from app.integrations.i_deepgram import normalize_language, to_mono

SONIOX_URL = "wss://stt-rt.soniox.com/transcribe-websocket"
MODEL = "stt-rt-v6"
TTS_URL = "wss://tts-rt.soniox.com/tts-websocket"
TTS_MODEL = "tts-rt-v2"
TTS_SAMPLE_RATE = 24000
DEFAULT_VOICE = "Adrian"
# Soniox closes an idle TTS connection after about 40 s without a stream or message.
TTS_KEEPALIVE_SECONDS = 20
CHUNK_MS = 100
RECEIVE_TIMEOUT = 20
END_TOKEN = "<end>"


@dataclass
class SonioxStreamMetadata:
    """Metadata for one Soniox streaming session."""

    sample_rate: int
    audio_duration_seconds: float
    chunks_sent: int = 0
    audio_started_at_seconds: float | None = None
    audio_finished_at_seconds: float | None = None
    original_texts: dict[int, str] = field(default_factory=dict)


def error_details(event: dict) -> str:
    """Status code and error type of a Soniox error, e.g. "HTTP 429, limit_exceeded".

    The error message is left out, because it can contain request data.
    """
    details = f"HTTP {event['error_code']}"
    if event.get("error_type"):
        details += f", {event['error_type']}"
    return details


def base_language(language: str) -> str:
    """Return the base language code, e.g. de for de-DE."""
    return normalize_language(language).split("-")[0]


class SonioxTranslatingSTTProvider:
    """STT provider whose final segments already contain the translation."""

    name = "soniox"

    def __init__(
        self,
        *,
        target_language: str,
        max_endpoint_delay_ms: int = 1500,
        terms: list[str] | None = None,
        translation_terms: list[tuple[str, str]] | None = None,
    ) -> None:
        if not 500 <= max_endpoint_delay_ms <= 3000:
            raise ValueError("max_endpoint_delay_ms must be between 500 and 3000.")
        self.target_language = base_language(target_language)
        self.max_endpoint_delay_ms = max_endpoint_delay_ms
        # Domain terms for recognition and their fixed translations (Soniox context).
        self.terms = [term.strip() for term in terms or [] if term.strip()]
        self.translation_terms = [
            (source.strip(), target.strip())
            for source, target in translation_terms or []
            if source.strip() and target.strip()
        ]
        self.metadata: SonioxStreamMetadata | None = None

    def _context(self) -> dict:
        """Soniox context with terms and translation terms; empty without a glossary.

        Soniox rejects a context above about 8,000 tokens with an error, so
        terms are never dropped silently.
        """
        context: dict = {}
        if self.terms:
            context["terms"] = self.terms
        if self.translation_terms:
            context["translation_terms"] = [
                {"source": source, "target": target}
                for source, target in self.translation_terms
            ]
        return context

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
        language = base_language(source_language)
        if cancel_event.is_set():
            return

        api_key = (os.getenv("SONIOX_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Missing environment variable: SONIOX_API_KEY")

        path = Path(audio_path)
        with wave.open(str(path), "rb") as audio:
            channels = audio.getnchannels()
            sample_rate = audio.getframerate()
            sample_width = audio.getsampwidth()
            compression = audio.getcomptype()
            duration = audio.getnframes() / sample_rate
        if compression != "NONE" or sample_width != 2:
            raise ValueError("Only uncompressed PCM16 WAV is supported.")
        if channels not in (1, 2):
            raise ValueError("The WAV file must be mono or stereo.")

        metadata = SonioxStreamMetadata(
            sample_rate=sample_rate, audio_duration_seconds=duration
        )
        self.metadata = metadata

        ws = websocket.create_connection(
            SONIOX_URL,
            header=[f"Authorization: Bearer {api_key}"],
            timeout=10,
        )
        config = {
            "model": MODEL,
            "audio_format": "pcm_s16le",
            "sample_rate": sample_rate,
            "num_channels": 1,
            "language_hints": [language],
            "enable_endpoint_detection": True,
            "max_endpoint_delay_ms": self.max_endpoint_delay_ms,
            "translation": {
                "type": "one_way",
                "target_language": self.target_language,
            },
        }
        context = self._context()
        if context:
            config["context"] = context
        ws.send(json.dumps(config))

        stop = threading.Event()
        sender_done = threading.Event()
        sender_errors: list[Exception] = []
        sender_finished_at = 0.0

        def send_audio() -> None:
            nonlocal sender_finished_at
            try:
                with wave.open(str(path), "rb") as audio:
                    frames_per_chunk = max(1, round(sample_rate * CHUNK_MS / 1000))
                    frames_sent = 0
                    send_started = time.perf_counter()
                    metadata.audio_started_at_seconds = send_started - started_at
                    while not stop.is_set() and not cancel_event.is_set():
                        raw_chunk = audio.readframes(frames_per_chunk)
                        if not raw_chunk:
                            break
                        frames_sent += len(raw_chunk) // (channels * sample_width)
                        # Wait until the chunk has been spoken before sending it, like real-time input.
                        delay = max(
                            0.0,
                            send_started
                            + frames_sent / sample_rate
                            - time.perf_counter(),
                        )
                        if stop.wait(delay) or cancel_event.is_set():
                            return
                        ws.send_binary(to_mono(raw_chunk, channels))
                        metadata.chunks_sent += 1
                if not stop.is_set() and not cancel_event.is_set():
                    metadata.audio_finished_at_seconds = (
                        time.perf_counter() - started_at
                    )
                    # An empty text frame ends the stream.
                    ws.send("")
            except Exception as error:
                sender_errors.append(error)
                stop.set()
            finally:
                sender_finished_at = time.monotonic()
                sender_done.set()

        sender = threading.Thread(target=send_audio, name="soniox-audio-sender")
        segment_id = 1
        original: list[dict] = []
        translated: list[str] = []

        def flush() -> None:
            nonlocal segment_id, original, translated
            text = "".join(translated).strip()
            original_text = "".join(token["text"] for token in original).strip()
            if text:
                starts = [
                    t["start_ms"] for t in original if t.get("start_ms") is not None
                ]
                ends = [t["end_ms"] for t in original if t.get("end_ms") is not None]
                start = min(starts) / 1000 if starts else None
                end = max(ends) / 1000 if ends else None
                metadata.original_texts[segment_id] = original_text
                on_segment(
                    STTSegment(
                        segment_id=segment_id,
                        text=text,
                        is_final=True,
                        start_seconds=start,
                        duration_seconds=(end - start)
                        if start is not None and end is not None
                        else None,
                        received_at_seconds=time.perf_counter() - started_at,
                        speech_final=True,
                    )
                )
                segment_id += 1
            original, translated = [], []

        try:
            ws.settimeout(1.0)
            sender.start()
            while True:
                if cancel_event.is_set():
                    break
                if sender_errors:
                    raise RuntimeError("Audio transmission failed.") from sender_errors[
                        0
                    ]
                if (
                    sender_done.is_set()
                    and time.monotonic() - sender_finished_at > RECEIVE_TIMEOUT
                ):
                    raise TimeoutError(
                        "Soniox did not finish the streaming session in time."
                    )
                try:
                    message = ws.recv()
                except websocket.WebSocketTimeoutException:
                    continue
                except websocket.WebSocketConnectionClosedException:
                    message = ""
                if not message:
                    if cancel_event.is_set():
                        break
                    # A closed connection without "finished" would otherwise count as a
                    # successful run with a partial translation.
                    if not sender_done.wait(timeout=1.0):
                        raise RuntimeError(
                            "WebSocket closed during audio transmission."
                        )
                    if sender_errors:
                        raise RuntimeError(
                            "Audio transmission failed."
                        ) from sender_errors[0]
                    raise RuntimeError(
                        "Soniox closed the connection before the session finished."
                    )

                event = json.loads(message)
                if event.get("error_code") is not None:
                    raise RuntimeError(
                        f"Soniox reported an error ({error_details(event)})."
                    )
                for token in event.get("tokens", []):
                    if not token.get("is_final"):
                        continue
                    if token.get("text") == END_TOKEN:
                        flush()
                    elif token.get("translation_status") == "translation":
                        translated.append(token.get("text", ""))
                    else:
                        original.append(token)
                if event.get("finished"):
                    flush()
                    break
        finally:
            stop.set()
            try:
                ws.close()
            finally:
                if sender.ident is not None:
                    sender.join()


def pcm_to_wav(pcm: bytes, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    """Wrap mono PCM16 samples in a WAV container."""
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(pcm)
    return buffer.getvalue()


def voice_for(language: str) -> str:
    """Voice for the target language: SONIOX_TTS_VOICE_<LANG>, then SONIOX_TTS_VOICE, then a default voice."""
    code = base_language(language).upper()
    return (
        (os.getenv(f"SONIOX_TTS_VOICE_{code}") or "").strip()
        or (os.getenv("SONIOX_TTS_VOICE") or "").strip()
        or DEFAULT_VOICE
    )


class SonioxTTSProvider:
    """Soniox real-time TTS; each segment is synthesized as its own stream on one connection."""

    name = "soniox"
    audio_format = "wav"

    def __init__(
        self, *, target_language: str, speed: float = 1.0, timeout_seconds: float = 10.0
    ) -> None:
        if not 0.7 <= speed <= 1.3:
            raise ValueError("Soniox TTS speed must be between 0.7 and 1.3.")
        api_key = (os.getenv("SONIOX_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Missing environment variable: SONIOX_API_KEY")
        self.language = base_language(target_language)
        self.voice = voice_for(self.language)
        self.speed = speed
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._ws = None
        self._streams = 0
        # The lock keeps keepalive messages and stream messages from overlapping.
        self._lock = threading.Lock()
        self._streaming = False
        self._stop_keepalive = threading.Event()
        self._keepalive_thread: threading.Thread | None = None

    def _connection(self):
        if self._ws is None:
            self._ws = websocket.create_connection(
                TTS_URL,
                header=[f"Authorization: Bearer {self._api_key}"],
                timeout=self._timeout,
            )
            self._keepalive_thread = threading.Thread(
                target=self._keep_alive, name="soniox-tts-keepalive", daemon=True
            )
            self._keepalive_thread.start()
        return self._ws

    def _keep_alive(self) -> None:
        """Send a keepalive message while no stream is active, so the idle connection stays open."""
        while not self._stop_keepalive.wait(TTS_KEEPALIVE_SECONDS):
            with self._lock:
                if self._ws is None or self._streaming:
                    continue
                try:
                    self._ws.send(json.dumps({"keep_alive": True}))
                except Exception:
                    # The next stream reports a closed connection itself.
                    return

    def warm_up(self) -> None:
        """Open the WebSocket now, so the first segment does not include the connection setup."""
        self._connection()

    def synthesize(self, text: str) -> bytes:
        return self.synthesize_stream(text, on_chunk=lambda chunk: None)

    def synthesize_stream(
        self, text: str, *, on_chunk: Callable[[bytes], None]
    ) -> bytes:
        """Send the text as one stream, pass PCM16 chunks to on_chunk and return the complete WAV."""
        if not text.strip():
            raise ValueError("Text must not be empty.")
        ws = self._connection()
        self._streams += 1
        stream_id = f"segment-{self._streams}"
        config = {
            "model": TTS_MODEL,
            "language": self.language,
            "voice": self.voice,
            "audio_format": "pcm_s16le",
            "sample_rate": TTS_SAMPLE_RATE,
            "stream_id": stream_id,
        }
        if self.speed != 1.0:
            config["speed"] = self.speed
        with self._lock:
            self._streaming = True
            ws.send(json.dumps(config))
            ws.send(
                json.dumps({"text": text, "text_end": True, "stream_id": stream_id})
            )
        try:
            return self._receive_stream(ws, stream_id, on_chunk)
        finally:
            with self._lock:
                self._streaming = False

    def _receive_stream(
        self, ws, stream_id: str, on_chunk: Callable[[bytes], None]
    ) -> bytes:
        """Collect the audio of one stream until Soniox marks it as terminated."""
        collected = bytearray()
        pending = b""
        while True:
            try:
                message = ws.recv()
            except websocket.WebSocketTimeoutException:
                raise TimeoutError("Soniox TTS did not respond in time.") from None
            if not message:
                raise RuntimeError("Soniox TTS closed the connection.")
            event = json.loads(message)
            if event.get("stream_id") not in (None, stream_id):
                continue
            if event.get("error_code") is not None:
                raise RuntimeError(
                    f"Soniox TTS reported an error ({error_details(event)})."
                )
            if event.get("audio"):
                # Keep PCM16 sample boundaries across chunks.
                pending += base64.b64decode(event["audio"])
                size = len(pending) - len(pending) % 2
                if size:
                    chunk, pending = pending[:size], pending[size:]
                    on_chunk(chunk)
                    collected.extend(chunk)
            if event.get("terminated"):
                break
        if pending:
            raise ValueError("Incomplete PCM16 sample at end of stream.")
        if not collected:
            raise RuntimeError("Soniox TTS returned no audio data.")
        return pcm_to_wav(bytes(collected))

    def close(self) -> None:
        self._stop_keepalive.set()
        if self._keepalive_thread is not None:
            self._keepalive_thread.join()
            self._keepalive_thread = None
        with self._lock:
            if self._ws is not None:
                self._ws.close()
                self._ws = None
