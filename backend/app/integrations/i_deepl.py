"""DeepL translation with one reusable client per streaming run."""

import os

import deepl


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
        # Client setup is outside segment timing. Warm-up is opt-in via warm_up().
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
        """Send a usage request to open the connection before measurement; translates no text.

        Keys with restricted permissions may not read the usage and get HTTP 403.
        The connection is open after that response as well, so this does not stop the run.
        """
        if self._client is None:
            raise RuntimeError("DeepL translator is closed.")
        try:
            self._client.get_usage()
        except deepl.AuthorizationException:
            pass

    def __enter__(self) -> "DeepLTranslationProvider":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Release the HTTP session after the worker has finished."""
        if self._client is not None:
            self._client.close()
            self._client = None
