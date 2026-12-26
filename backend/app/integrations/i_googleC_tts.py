# Provider-Integration: Google Cloud Text-to-Speech.

# TTSProvider: close(), synthesize(text) -> bytes, audio_format
# Source: https://docs.cloud.google.com/text-to-speech/docs/create-audio-text-streaming?hl=de
# Documentation: https://aylinbuekuelmez.github.io/vier-live-translation-docs/phase-1-modellrecherche/google-cloud/

"""! Voice: Chirp 3 HD Only these voices can stream. The voice name (e.g. "Kore") exists in all
project languages, so the same voice is used across all langSuage directions."""

import os
import wave
from collections.abc import Callable, Iterator
from io import BytesIO

from google.api_core.client_options import ClientOptions
from google.cloud import texttospeech

from app.integrations.i_google_common import close_client, to_bcp47

SAMPLE_RATE = 24000
MODEL_ID = "google-cloud-tts-chirp3-hd"
DEFAULT_VOICE_NAME = "Kore"


# removes a WAV header from a streamed chunk, because the streaming API may put one on the first chunk.
def _strip_wav_header(chunk: bytes) -> bytes:
    if chunk[:4] != b"RIFF":
        return chunk
    marker = chunk.find(b"data", 12, 200)
    if marker == -1:
        return chunk[44:]
    return chunk[marker + 8 :]


# Wrap raw mono PCM16 at SAMPLE_RATE in a WAV container.
def _pcm_to_wav(pcm: bytes) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(pcm)
    return buffer.getvalue()


#
class GoogleTTSProvider:
    name = "google_tts"

    # It stores the timeout and speaking rate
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

        self.timeout_seconds = timeout_seconds
        self.speaking_rate = speaking_rate

        # Picks the voice from one of these or non
        full_name = voice or os.getenv("GOOGLE_TTS_VOICE") or None
        if full_name:
            self.voice = full_name
        else:
            short = os.getenv("GOOGLE_TTS_VOICE_NAME", DEFAULT_VOICE_NAME)
            self.voice = f"{self.language_code}-Chirp3-HD-{short}"
            # supports_streaming to true only if the voice name contains Chirp3-HD
        self.supports_streaming = "Chirp3-HD" in self.voice

        # EU-Endpunkt für die Datenresidenz; ohne Angabe nutzt der Client den globalen Endpunkt
        self.endpoint = os.getenv(
            "GOOGLE_TTS_ENDPOINT", "eu-texttospeech.googleapis.com"
        )
        self.client = texttospeech.TextToSpeechClient(
            client_options=ClientOptions(api_endpoint=self.endpoint)
        )

    @property
    def audio_format(self) -> str:
        return "wav"

    # imported helper to close the client
    def close(self) -> None:
        close_client(self.client)

    # text in - audio out. Non-streaming path and returns a complete WAV file.
    def synthesize(self, text: str) -> bytes:
        if not text.strip():
            raise ValueError("TTS: empty tSext")

        audio_config = {
            "audio_encoding": texttospeech.AudioEncoding.LINEAR16,
            "sample_rate_hertz": SAMPLE_RATE,
        }
        if self.speaking_rate is not None:
            audio_config["speaking_rate"] = self.speaking_rate

        response = self.client.synthesize_speech(
            input=texttospeech.SynthesisInput(text=text),
            voice=texttospeech.VoiceSelectionParams(
                language_code=self.language_code,
                name=self.voice,
            ),
            audio_config=texttospeech.AudioConfig(**audio_config),
            timeout=self.timeout_seconds,
        )

        audio = response.audio_content
        if audio[:4] != b"RIFF":
            raise RuntimeError("Google TTS returned no WAV data.")
        return audio

    # Streaming in chunks
    def synthesize_stream(
        self, text: str, *, on_chunk: Callable[[bytes], None]
    ) -> bytes:
        if not text.strip():
            raise ValueError("TTS: empty text")
        # No streaming for this voice: synthesize everything, report one chunk.
        if not self.supports_streaming:
            wav = self.synthesize(text)
            with wave.open(BytesIO(wav), "rb") as audio:
                on_chunk(audio.readframes(audio.getnframes()))
            return wav

        streaming_audio_config = {
            "audio_encoding": texttospeech.AudioEncoding.PCM,
            "sample_rate_hertz": SAMPLE_RATE,
        }
        if self.speaking_rate is not None:
            streaming_audio_config["speaking_rate"] = self.speaking_rate

        config_request = texttospeech.StreamingSynthesizeRequest(
            streaming_config=texttospeech.StreamingSynthesizeConfig(
                voice=texttospeech.VoiceSelectionParams(
                    language_code=self.language_code, name=self.voice
                ),
                streaming_audio_config=texttospeech.StreamingAudioConfig(
                    **streaming_audio_config
                ),
            )
        )

        def requests() -> Iterator[texttospeech.StreamingSynthesizeRequest]:
            # The first request carries only the config. Every later one carries text.
            yield config_request
            yield texttospeech.StreamingSynthesizeRequest(
                input=texttospeech.StreamingSynthesisInput(text=text)
            )

        responses = self.client.streaming_synthesize(
            requests(), timeout=self.timeout_seconds
        )
        pcm_parts: list[bytes] = []
        try:
            for response in responses:
                pcm = (
                    _strip_wav_header(response.audio_content)
                    if not pcm_parts
                    else response.audio_content
                )
                if not pcm:
                    continue
                pcm_parts.append(pcm)
                on_chunk(pcm)
        finally:
            # End the gRPC call, also when on_chunk raised.
            cancel = getattr(responses, "cancel", None)
            if cancel:
                try:
                    cancel()
                except Exception:
                    pass

        data = b"".join(pcm_parts)
        if not data:
            raise RuntimeError("Google TTS streaming returned no audio.")
        return _pcm_to_wav(data[: len(data) - len(data) % 2])
