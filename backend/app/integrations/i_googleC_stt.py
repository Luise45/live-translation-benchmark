# speech to text
import os
from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
import google.auth

LANG_MAP = {
    "de": "de-DE",
    "en": "en-US",
    "fr": "fr-FR",
    "it": "it-IT",
    "es": "es-ES",
    "pl": "pl-PL",
    "bg": "bg-BG",
}

def _default_project() -> str:
  # project id form environment variable 
    project = os.getenv("GOOGLE_CLOUD_PROJECT") or google.auth.default()[1]
    if not project:
        raise RuntimeError(
            "Google Cloud project ID not found"
        )
    return project

class GoogleSTT:
    def __init__(
        self,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
    ):
        self.project = project or _default_project()
        self.location = location or os.getenv("GOOGLE_STT_LOCATION", "eu")
        self.model = model or os.getenv("GOOGLE_STT_MODEL", "chirp_3")
        self.timeout = timeout

        endpoint = (
            "speech.googleapis.com"
            if self.location == "global"
            else f"{self.location}-speech.googleapis.com"
        )
        self.client = SpeechClient(client_options=ClientOptions(api_endpoint=endpoint))
        self.recognizer = (
            f"projects/{self.project}/locations/{self.location}/recognizers/_"
        )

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
        lang_code = LANG_MAP.get(lang, lang)  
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