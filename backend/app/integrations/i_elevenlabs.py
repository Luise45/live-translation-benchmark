"""ElevenLabs TTS with one reusable HTTP session per cascade run."""

import math
import os
import re
import wave
from collections.abc import Callable
from io import BytesIO
from urllib.parse import quote

import requests

MODEL_ID = "eleven_flash_v2_5"
DEFAULT_API_URL = "https://api.elevenlabs.io"
SAMPLE_RATE = 24000
# Flash v2.5 model-specific output languages; checked 2026-12-07.
# https://elevenlabs.io/docs/overview/models
SUPPORTED_LANGUAGES = frozenset(
    "en ja zh de hi fr ko pt it es id nl tr fil pl sv bg ro ar cs el fi hr ms sk da ta uk ru hu no vi".split()
)


def validate_speed(speed: float) -> float:
    """Accept the Flash v2.5 speech speed range 0.7 to 1.2 (1.0 is the provider default)."""
    if (
        isinstance(speed, bool)
        or not isinstance(speed, (int, float))
        or not math.isfinite(speed)
        or not 0.7 <= speed <= 1.2
    ):
        raise ValueError("TTS speed must be a number between 0.7 and 1.2.")
    return float(speed)


def pcm_to_wav(pcm: bytes) -> bytes:
    """Wrap complete mono PCM16 samples in a 24 kHz WAV container."""
    if not pcm or len(pcm) % 2:
        raise ValueError("Expected non-empty PCM16 audio with complete samples.")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(pcm)
    return buffer.getvalue()


class ElevenLabsTTSProvider:
    """ElevenLabs TTS session for sequential calls from one TTS worker.

    target_language is validated against the model's supported languages.
    None leaves the language to ElevenLabs' automatic detection.
    timeout_seconds limits connection and read inactivity, not total run time.
    """

    name = "elevenlabs"

    def __init__(
        self,
        *,
        target_language: str | None = None,
        audio_format: str = "wav",
        timeout_seconds: float = 10.0,
        speed: float = 1.0,
    ) -> None:
        if audio_format not in {"wav", "mp3"}:
            raise ValueError("Audio format must be wav or mp3.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("TTS timeout must be a positive finite number.")
        self._speed = validate_speed(speed)
        language = None
        if target_language is not None:
            language = target_language.strip().replace("_", "-").split("-")[0].lower()
            if not re.fullmatch(r"[a-z]{2,3}", language):
                raise ValueError("Expected an ISO TTS language code, e.g. de or en.")
        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Language {language!r} is not supported by {MODEL_ID}.")
        api_key = (os.getenv("ELEVEN_API_KEY") or "").strip()
        # A voice for the target language (e.g. ELEVENLABS_VOICE_ID_DE) takes precedence.
        language_voice = (
            (os.getenv(f"ELEVENLABS_VOICE_ID_{language.upper()}") or "").strip()
            if language
            else ""
        )
        voice_id = (
            language_voice
            or (os.getenv("ELEVENLABS_VOICE_ID") or "").strip()
            or (os.getenv("VOICE_ID") or "").strip()
        )
        if not api_key:
            raise RuntimeError("Missing environment variable: ELEVEN_API_KEY")
        if not voice_id:
            raise RuntimeError(
                "Missing environment variable: ELEVENLABS_VOICE_ID (or legacy VOICE_ID)"
            )
        self._audio_format = audio_format
        self._voice_id = voice_id
        self._language = language
        self._timeout = timeout_seconds
        # Data residency accounts use their own host, e.g. https://api.eu.residency.elevenlabs.io.
        api_url = (os.getenv("ELEVENLABS_API_URL") or "").strip().rstrip(
            "/"
        ) or DEFAULT_API_URL
        if not api_url.startswith("https://"):
            raise ValueError("ELEVENLABS_API_URL must start with https://.")
        self._api_url = api_url
        self._url = f"{api_url}/v1/text-to-speech/{quote(voice_id, safe='')}"
        # Keep paid POST retries disabled (Requests default).
        self._session = requests.Session()
        self._session.headers.update({"xi-api-key": api_key})

    @property
    def audio_format(self) -> str:
        return self._audio_format

    @property
    def voice_id(self) -> str:
        """ElevenLabs voice ID used for synthesis; recorded in the result metadata."""
        return self._voice_id

    def warm_up(self) -> None:
        """Open the HTTP connection before measurement with a model list request; synthesizes no text.

        The status code is not checked: the request only opens the connection,
        and a key without permission for the model list must not stop the run.
        """
        if self._session is None:
            raise RuntimeError("ElevenLabs provider is closed.")
        with self._session.get(
            f"{self._api_url}/v1/models",
            timeout=self._timeout,
            allow_redirects=False,
        ):
            pass

    def synthesize(self, text: str) -> bytes:
        return self._synthesize(text)

    def synthesize_stream(
        self, text: str, *, on_chunk: Callable[[bytes], None]
    ) -> bytes:
        """Emit PCM16 mono/24 kHz blocks (or MP3 bytes), then return complete audio.

        Callbacks run during HTTP reception. Raising from a callback closes the
        response immediately. PCM sample boundaries are retained across reads.
        """
        return self._synthesize(text, on_chunk=on_chunk)

    def _synthesize(
        self, text: str, *, on_chunk: Callable[[bytes], None] | None = None
    ) -> bytes:
        if not text.strip():
            raise ValueError("Text must not be empty.")
        if self._session is None:
            raise RuntimeError("ElevenLabs provider is closed.")
        payload = {"text": text, "model_id": MODEL_ID}
        if self._language is not None:
            payload["language_code"] = self._language
        if self._speed != 1.0:
            payload["voice_settings"] = {"speed": self._speed}
        output_format = "pcm_24000" if self.audio_format == "wav" else "mp3_44100_128"
        with self._session.post(
            self._url + ("/stream" if on_chunk is not None else ""),
            params={"output_format": output_format},
            json=payload,
            headers={
                "Accept": "application/octet-stream"
                if self.audio_format == "wav"
                else "audio/mpeg"
            },
            timeout=self._timeout,
            allow_redirects=False,
            **({"stream": True} if on_chunk is not None else {}),
        ) as response:
            if not 200 <= response.status_code < 300:
                code = "unknown"
                try:
                    body = response.json()
                    detail = body.get("detail") if isinstance(body, dict) else None
                    if isinstance(detail, dict):
                        value = detail.get("code", detail.get("status"))
                        if isinstance(value, str) and re.fullmatch(
                            r"[a-z_]{1,60}", value
                        ):
                            code = value
                except ValueError:
                    pass
                raise RuntimeError(f"ElevenLabs HTTP {response.status_code} ({code})")
            if on_chunk is None:
                audio = response.content
            else:
                collected = bytearray()
                pending = b""
                for block in response.iter_content(chunk_size=1024):
                    if not block:
                        continue
                    pending += block
                    size = len(pending)
                    if self.audio_format == "wav":
                        size -= size % 2
                    if size:
                        chunk, pending = pending[:size], pending[size:]
                        on_chunk(chunk)
                        collected.extend(chunk)
                if pending:
                    raise ValueError("Incomplete PCM16 sample at end of stream.")
                audio = bytes(collected)
        if not audio:
            raise RuntimeError("ElevenLabs returned no audio data.")
        return pcm_to_wav(audio) if self.audio_format == "wav" else audio

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> "ElevenLabsTTSProvider":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
