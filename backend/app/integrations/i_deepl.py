"""DeepL translation with one reusable client per streaming run."""

import os

import deepl


class DeepLTranslator:
    """Owns a client for sequential calls from one translation worker.

    Client construction precedes segment timing. The first request may still
    include connection establishment unless warm_up() is explicitly requested.
    Do not share this instance between concurrent workers without checking
    the SDK's thread-safety guarantees.
    """

    name = "deepl"

    def __init__(self) -> None:
        api_key = (os.getenv("DEEPL_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Missing environment variable: DEEPL_API_KEY")
        # Client setup is outside segment timing. Warm-up is opt-in via warm_up().
        # Disable retries so failures remain visible in benchmark measurements.
        self._client = deepl.DeepLClient(api_key, timeout_s=10, max_retries=0)

    def translate(
        self, text: str, *, target_language: str, source_language: str,
    ) -> str:
        if self._client is None:
            raise RuntimeError("DeepL translator is closed.")
        result = self._client.translate_text(
            text, source_lang=source_language.replace("_", "-").split("-")[0].upper(),
            target_lang=target_language,
        )
        return result.text

    def warm_up(self) -> None:
        """Make an optional usage request before a warmed benchmark run.

        This does not translate text. It attempts to establish a reusable
        connection; reuse on a later request is not guaranteed by the network.
        """
        if self._client is None:
            raise RuntimeError("DeepL translator is closed.")
        self._client.get_usage()

    def __enter__(self) -> "DeepLTranslator":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Release the HTTP session after the worker has finished."""
        if self._client is not None:
            self._client.close()
            self._client = None


def translate_text(
    text: str, target_lang: str = "EN-US", source_lang: str = "DE"
) -> str:
    """Translate a standalone text; streaming reuses DeepLTranslator instead."""
    with DeepLTranslator() as translator:
        return translator.translate(text, target_language=target_lang, source_language=source_lang)


# Backward-compatible name; a separate empty subclass is unnecessary.
DeepLTranslationProvider = DeepLTranslator
