"""DeepL translation with one reusable client per streaming run."""

import os

import deepl

# Short text for the warm-up request; DeepL bills about five characters per turn.
WARM_UP_TEXT = "Hallo"


class DeepLTranslationProvider:
    """DeepL client for sequential calls from one translation worker.

    The client is created before segment timing starts. Without warm_up(), the
    first translation request includes connection setup.
    """

    name = "deepl"

    def __init__(self) -> None:
        api_key = (os.getenv("DEEPL_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Missing environment variable: DEEPL_API_KEY")
        # Client setup is outside segment timing; the cascade calls warm_up() before it.
        # Disable retries so failures remain visible in benchmark measurements.
        self._client = deepl.DeepLClient(api_key, timeout_s=10, max_retries=0)

    def translate(
        self,
        text: str,
        *,
        target_language: str,
        source_language: str,
    ) -> str:
        if self._client is None:
            raise RuntimeError("DeepL translator is closed.")
        result = self._client.translate_text(
            text,
            source_lang=source_language.replace("_", "-").split("-")[0].upper(),
            target_lang=target_language,
        )
        return result.text

    def warm_up(self) -> None:
        """Translate one short word before measurement to open the connection.

        A usage or language request is not enough, because keys with restricted
        permissions may only translate. A short translation works with every valid key,
        and an invalid key fails here, before any speech is sent to STT.
        """
        if self._client is None:
            raise RuntimeError("DeepL translator is closed.")
        self._client.translate_text(WARM_UP_TEXT, source_lang="DE", target_lang="EN-US")

    def __enter__(self) -> "DeepLTranslationProvider":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Release the HTTP session after the worker has finished."""
        if self._client is not None:
            self._client.close()
            self._client = None
