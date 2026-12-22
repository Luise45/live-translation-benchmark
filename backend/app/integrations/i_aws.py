"""AWS service adapters for the streaming cascade"""

MAX_TRANSLATE_TEXT_BYTES = 10_000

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
