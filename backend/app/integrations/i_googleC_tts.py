# Provider-Integration: Google Cloud Text-to-Speech.
from google.cloud import texttospeech
import os
import wave
from collections.abc import Callable
from io import BytesIO
from google.cloud import texttospeech
from app.integrations.i_google_common import close_client, to_bcp47

SAMPLE_RATE = 24000
MODEL_ID = "google-cloud-tts"

class GoogleTTS:
    name = "google_tts"
    def __init__(
        self,
        *,
        target_language: str,
        timeout_seconds: float = 10.0,
        voice: str | None = None,
        speaking_rate: float | None = None,
    ) -> None:
        self.language_code = to_bcp47(target_language)
        if "-" not in self.language_code:
            # Unkown language stops at first api call
            raise ValueError(f"Unsupported TTS language: {target_language!r}")
        self.client = texttospeech.TextToSpeechClient()
        self.timeout_seconds = timeout_seconds
        self.voice = voice or os.getenv("GOOGLE_TTS_VOICE") or None
    
    @property
    def audio_format(self) -> str:
        return "wav"

    def close(self) -> None:
        close_client(self.client)

# text in - audio out
    def synthesize(self, text: str) -> bytes:
        if not text.strip():
            raise ValueError("TTS: leerer Text")

        lang_code = to_bcp47(self.language_code)
        voice_name = self.voices.get(lang_code)
       

        audio_config = {
            "audio_encoding": texttospeech.AudioEncoding.LINEAR16,
            "sample_rate_hertz": SAMPLE_RATE,
        }
        if self.speaking_rate is not None:
            audio_config["speaking_rate"] = self.speaking_rate

        response = self.client.synthesize_speech(
            input=texttospeech.SynthesisInput(text=text),
            voice = texttospeech.VoiceSelectionParams(
                language_code=lang_code,
                name=voice_name,
            ),
            audio_config=texttospeech.AudioConfig(**audio_config),
            timeout=self.timeout_seconds,
        )

        audio = response.audio_content 
        if audio[:4] != b"RIFF":
            raise RuntimeError("Google TTS returned no WAV data.")
        return audio
    
    # no streaming support yet. 
    # No custom voices. 