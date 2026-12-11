# streaming STT (gRPC)
# speech to text v2 

import os
import threading
import time
import wave
from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
import google.auth
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
import numpy as np


from app.core.models import STTSegment
from app.integrations.i_google_common import (
    close_client,
    default_project,
    normalize_language,
    to_bcp47,
)

CHUNK_MS = 100
RECEIVE_TIMEOUT = 20


def to_mono(pcm_data: bytes, channels: int) -> bytes:
    if channels == 1:
        return pcm_data
    if channels != 2 or len(pcm_data) % 4:
        raise ValueError("Expected complete stereo PCM16 frames.")
    samples = np.frombuffer(pcm_data, dtype="<i2").reshape(-1, 2).astype(np.int32)
    mono = (samples[:, 0] + samples[:, 1]) // 2
    return mono.astype("<i2").tobytes()


def _seconds(offset) -> float | None:
    total = getattr(offset, "total_seconds", None)
    return float(total()) if total else None


@dataclass
class GoogleStreamMetadata:

    original_channels: int
    sample_rate: int
    audio_duration_seconds: float
    chunks_sent: int = 0
    audio_finished_at_seconds: float | None = None
    request_id: str | None = None
    audio_started_at_seconds: float | None = None


def _default_project() -> str:
  # project id form environment variable 
    project = os.getenv("GOOGLE_CLOUD_PROJECT") or google.auth.default()[1]
    if not project:
        raise RuntimeError(
            "Google Cloud project ID not found"
        )
    return project

class GoogleStreamingSTTProvider:
    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        interim_results: bool = True,
    ) -> None:
        
        self.project = project or _default_project()
        self.location = location or os.getenv("GOOGLE_STT_LOCATION", "eu")
        self.model = model or os.getenv("GOOGLE_STT_MODEL", "chirp_3")
        self.interim_results = interim_results
        self.metadata: GoogleStreamMetadata | None = None

        endpoint = (
            "speech.googleapis.com"
            if self.location == "global"
            else f"{self.location}-speech.googleapis.com"
        )
        self.client = SpeechClient(client_options=ClientOptions(api_endpoint=endpoint))
        self.recognizer = (
            f"projects/{self.project}/locations/{self.location}/recognizers/_"
        )
    def close(self) -> None:
        close_client(self.client)
        
    def _config(self, audio: bytes, sample_rate: int, lang_code: str):
        if audio[:4] == b"RIFF":
            decoding = {"auto_decoding_config": cloud_speech.AutoDetectDecodingConfig()}
        else:
            decoding = {
                "explicit_decoding_config": cloud_speech.ExplicitDecodingConfig(
                    encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                    sample_rate_hertz=sample_rate,
                    audio_channel_count=1,
                )
            }
        return cloud_speech.RecognitionConfig(
            language_codes=[lang_code],
            model=self.model,
            **decoding,
        )
    def transcribe(self, audio: bytes, sample_rate: int, lang: str) -> str:
        lang_code = to_bcp47(lang)
        request = cloud_speech.RecognizeRequest(
            recognizer=self.recognizer,
            config=self._config(audio, sample_rate, lang_code),
            content=audio,
        )
        response = self.client.recognize(request=request, timeout=self.timeout)
        parts = [
            r.alternatives[0].transcript.strip()
            for r in response.results
            if r.alternatives
        ]
        return " ".join(p for p in parts if p)