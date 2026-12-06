"""ElevenLabs TTS with one reusable HTTP session per cascade run."""

from io import BytesIO
import math
import os
from pathlib import Path
import re
from urllib.parse import quote
import wave

import requests

MODEL_ID = "eleven_flash_v2_5"
SAMPLE_RATE = 24000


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
    """Owns a session for sequential synthesis calls from one TTS worker.

    Streaming-cascade callers configure target_language explicitly. None is
    retained only for legacy standalone MP3 calls that use language detection.
    timeout_seconds bounds connection and read inactivity, not total run time.
    """

    name = "elevenlabs"

    def __init__(self, *, target_language: str | None = None,
                 audio_format: str = "wav", timeout_seconds: float = 10.0) -> None:
        if audio_format not in {"wav", "mp3"}:
            raise ValueError("Audio format must be wav or mp3.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("TTS timeout must be a positive finite number.")
        language = None
        if target_language is not None:
            language = target_language.strip().replace("_", "-").split("-")[0].lower()
            if not re.fullmatch(r"[a-z]{2}", language):
                raise ValueError("Expected a two-letter TTS language code, e.g. de or en.")
        api_key = (os.getenv("ELEVEN_API_KEY") or "").strip()
        voice_id = ((os.getenv("ELEVENLABS_VOICE_ID") or "").strip()
                    or (os.getenv("VOICE_ID") or "").strip())
        if not api_key:
            raise RuntimeError("Missing environment variable: ELEVEN_API_KEY")
        if not voice_id:
            raise RuntimeError("Missing environment variable: ELEVENLABS_VOICE_ID (or legacy VOICE_ID)")
        self._audio_format = audio_format
        self._language = language
        self._timeout = timeout_seconds
        self._url = f"https://api.elevenlabs.io/v1/text-to-speech/{quote(voice_id, safe='')}"
        self._session = requests.Session()
        # Do not retry paid POST requests implicitly.
        self._session.headers.update({"xi-api-key": api_key})

    @property
    def audio_format(self) -> str:
        return self._audio_format

    def synthesize(self, text: str) -> bytes:
        if not text.strip():
            raise ValueError("Text must not be empty.")
        if self._session is None:
            raise RuntimeError("ElevenLabs provider is closed.")
        payload = {"text": text, "model_id": MODEL_ID}
        if self._language is not None:
            payload["language_code"] = self._language
        output_format = "pcm_24000" if self.audio_format == "wav" else "mp3_44100_128"
        with self._session.post(
            self._url, params={"output_format": output_format}, json=payload,
            headers={"Accept": "application/octet-stream" if self.audio_format == "wav" else "audio/mpeg"},
            timeout=self._timeout, allow_redirects=False,
        ) as response:
            if not 200 <= response.status_code < 300:
                # Do not include an untrusted response body or credentials in errors.
                code = "unknown"
                try:
                    body = response.json()
                    detail = body.get("detail") if isinstance(body, dict) else None
                    if isinstance(detail, dict):
                        value = detail.get("code", detail.get("status"))
                        if isinstance(value, str) and re.fullmatch(r"[a-z_]{1,60}", value):
                            code = value
                except ValueError:
                    pass
                raise RuntimeError(f"ElevenLabs HTTP {response.status_code} ({code})")
            audio = response.content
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


def synthesize_audio(text: str) -> bytes:
    """Preserve the standalone MP3 API; streaming runs reuse a provider instead."""
    with ElevenLabsTTSProvider(audio_format="mp3") as provider:
        return provider.synthesize(text)


def synthesize_mp3(text: str, output_path: str) -> str:
    """Compatibility helper used by the existing file-based cascade runner."""
    audio = synthesize_audio(text)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio)
    return str(path)
