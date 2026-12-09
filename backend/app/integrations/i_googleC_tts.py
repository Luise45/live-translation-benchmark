# Provider-Integration: Google Cloud Text-to-Speech.
from google.cloud import texttospeech

LANG_MAP = {
    "de": "de-DE",
    "en": "en-US",
    "fr": "fr-FR",
    "it": "it-IT",
    "es": "es-ES",
    "pl": "pl-PL",
    "bg": "bg-BG",
}

class GoogleTTS:
    def __init__(
        self,
        voices: dict[str, str] | None = None,
        sample_rate: int = 16000,
    ):
    
        self.client = texttospeech.TextToSpeechClient()
        self.voices = voices
        self.sample_rate = sample_rate

# text in - audio out
    def synthesize(self, text: str, lang: str) -> bytes:
        if not text.strip():
            raise ValueError("TTS: leerer Text")

        lang_code = LANG_MAP.get(lang, lang)  
        voice_name = self.voices.get(lang_code)

        voice = texttospeech.VoiceSelectionParams(
            language_code=lang_code,
            name=voice_name,  
        )
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            sample_rate_hertz=self.sample_rate,
        )

        response = self.client.synthesize_speech(
            input=texttospeech.SynthesisInput(text=text),
            voice=voice,
            audio_config=audio_config,
        )
        return response.audio_content 
    # no streaming support yet. 
    # No custom voices. 