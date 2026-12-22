"""AWS service adapters for the streaming cascade"""

from collections.abc import Callable
from dataclasses import dataclass

from app.core.audio_polly import pcm_to_wav

MAX_TRANSLATE_TEXT_BYTES = 10_000

POLLY_SAMPLE_RATE = 16000
POLLY_CHUNK_BYTES = 3200
MAX_POLLY_TEXT_CHARACTERS = 3000

TRANSLATE_LANGUAGE_CODES = frozenset({
    "ar",
    "bg",
    "bn",
    "de",
    "en",
    "es",
    "et",
    "fr",
    "it",
    "pl",
    "ru",
    "tr",
    "es-MX",
    "fr-CA",
})

TRANSLATE_LANGUAGE_ALIASES = {
    "ar-xa": "ar",
    "ar-sa": "ar",
    "ar-ae": "ar",
    "arb": "ar",
    "bg-bg": "bg",
    "bn-in": "bn",
    "de-de": "de",
    "de-ch": "de",
    "en-us": "en",
    "en-gb": "en",
    "en-au": "en",
    "es-es": "es",
    "es-us": "es",
    "es-mx": "es-MX",
    "et-ee": "et",
    "et-et": "et",
    "fr-fr": "fr",
    "fr-ca": "fr-CA",
    "it-it": "it",
    "pl-pl": "pl",
    "ru-ru": "ru",
    "tr-tr": "tr",
}


def translate_language_code(language: str) -> str:
    """Resolve a configured language to an Amazon Translate language code."""

    normalized_code = language.strip().replace("_", "-").lower()

    aws_code = TRANSLATE_LANGUAGE_ALIASES.get(
        normalized_code,
        normalized_code,
    )

    if aws_code not in TRANSLATE_LANGUAGE_CODES:
        raise ValueError(
            f"Unsupported or not configured Amazon Translate language: {language}"
        )

    return aws_code


def create_aws_client(service: str, region: str):
    """ create_aws_client("polly", region)"""
    """Create an AWS client using the standard credential provider chain."""

    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        raise RuntimeError(
            "AWS SDK is missing. Run uv sync --python 3.12 --extra aws."
        ) from error

    return boto3.client(
        service,
        region_name=region,
        config=Config(
            connect_timeout=10,
            read_timeout=20,
            retries={
                "mode": "standard",
                "total_max_attempts": 1,
            },
        ),
    )


class AWSTranslationProvider:
    """Translate individual text segments using Amazon Translate."""

    name = "amazon-translate"

    def __init__(self, *, region: str) -> None:
        self._client = create_aws_client("translate", region)
        self.request_characters = 0

    def close(self) -> None:
        """Release the underlying AWS client."""

        if self._client is not None:
            client, self._client = self._client, None
            client.close()

    def translate(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str,
    ) -> str:

        if self._client is None:
            raise RuntimeError(
                "Amazon Translate client has already been closed."
            )

        if not text.strip():
            raise ValueError(
                "Amazon Translate requires non-empty text."
            )

        source_code = translate_language_code(source_language)
        target_code = translate_language_code(target_language)

        if source_code == target_code:
            return text

        if len(text.encode("utf-8")) > MAX_TRANSLATE_TEXT_BYTES:
            raise ValueError(
                "Amazon Translate text exceeds the 10,000-byte request limit."
            )

        response = self._client.translate_text(
            Text=text,
            SourceLanguageCode=source_code,
            TargetLanguageCode=target_code,
        )

        self.request_characters += len(text)

        translated_text = response.get("TranslatedText")

        if not isinstance(translated_text, str) or not translated_text.strip():
            raise ValueError(
                "Amazon Translate returned no usable translation."
            )

        return translated_text


@dataclass(frozen=True)
class PollyVoice:
    language_code: str
    voice_id: str
    engine: str


POLLY_VOICES = {
    "de": PollyVoice("de-DE", "Vicki", "neural"),
    "en": PollyVoice("en-US", "Joanna", "neural"),
    "fr": PollyVoice("fr-FR", "Lea", "neural"),
    "it": PollyVoice("it-IT", "Bianca", "neural"),
    "es": PollyVoice("es-ES", "Lucia", "neural"),
    "pl": PollyVoice("pl-PL", "Ola", "neural"),
    "ar": PollyVoice("arb", "Zeina", "standard"),
    "ru": PollyVoice("ru-RU", "Tatyana", "standard"),
    "tr": PollyVoice("tr-TR", "Burcu", "neural"),
    "en-gb": PollyVoice("en-GB", "Amy", "neural"),
    "en-au": PollyVoice("en-AU", "Olivia", "neural"),
    "de-ch": PollyVoice("de-CH", "Sabrina", "neural"),
    "fr-ca": PollyVoice("fr-CA", "Gabrielle", "neural"),
    "es-mx": PollyVoice("es-MX", "Mia", "neural"),
    "es-us": PollyVoice("es-US", "Lupe", "neural"),
    "ar-ae": PollyVoice("ar-AE", "Hala", "neural"),
}


def polly_voice_for_language(language: str) -> PollyVoice:
    """Resolve a configured Polly voice for a target language."""

    normalized_code = language.strip().replace("_", "-").lower()

    if normalized_code == "ar-xa":
        normalized_code = "ar"

    if normalized_code in POLLY_VOICES:
        return POLLY_VOICES[normalized_code]

    for voice in POLLY_VOICES.values():
        if voice.language_code.lower() == normalized_code:
            return voice

    raise ValueError(
        f"Unsupported or not configured Amazon Polly language: {language}"
    )


class AWSPollyProvider:
    """Stream synthesized speech for individual translated segments."""

    name = "amazon-polly"
    audio_format = "wav"
    sample_rate = POLLY_SAMPLE_RATE

    def __init__(
        self,
        *,
        region: str,
        target_language: str,
    ) -> None:
        self.voice = polly_voice_for_language(target_language)
        self._client = create_aws_client("polly", region)

        self.request_characters: int | None = 0

    def close(self) -> None:
        """Release the underlying AWS client."""

        if self._client is not None:
            client, self._client = self._client, None
            client.close()

    def _record_character_usage(
        self,
        response: dict[str, object],
    ) -> None:
        """Collect reported usage without inventing missing billing data."""

        request_characters = response.get("RequestCharacters")

        if type(request_characters) is not int or request_characters < 0:
            self.request_characters = None
        elif self.request_characters is not None:
            self.request_characters += request_characters

    def synthesize_stream(
        self,
        text: str,
        *,
        on_chunk: Callable[[bytes], None],
    ) -> bytes:

        if self._client is None:
            raise RuntimeError(
                "Amazon Polly client has already been closed."
            )

        if not text.strip():
            raise ValueError(
                "Amazon Polly requires non-empty text."
            )

        if len(text) > MAX_POLLY_TEXT_CHARACTERS:
            raise ValueError(
                "Amazon Polly text exceeds the 3,000-character request limit."
            )

        response = self._client.synthesize_speech(
            Text=text,
            TextType="text",
            VoiceId=self.voice.voice_id,
            LanguageCode=self.voice.language_code,
            Engine=self.voice.engine,
            OutputFormat="pcm",
            SampleRate=str(self.sample_rate),
        )

        body = response.get("AudioStream")

        if body is None:
            raise ValueError(
                "Amazon Polly returned no audio stream."
            )

        collected_pcm = bytearray()
        pending = b""

        try:
            if response.get("ContentType") != "audio/pcm":
                raise ValueError(
                    "Amazon Polly returned an unexpected audio encoding."
                )

            self._record_character_usage(response)

            for block in body.iter_chunks(
                chunk_size=POLLY_CHUNK_BYTES
            ):
                if not block:
                    continue

                block = pending + block

                complete_length = len(block) - len(block) % 2

                pending = block[complete_length:]

                if complete_length:
                    pcm_chunk = block[:complete_length]

                    on_chunk(pcm_chunk)
                    collected_pcm.extend(pcm_chunk)

            if pending or not collected_pcm:
                raise ValueError(
                    "Amazon Polly returned empty or incomplete PCM audio."
                )

        finally:
            body.close()

        return pcm_to_wav(
            bytes(collected_pcm),
            self.sample_rate,
        )