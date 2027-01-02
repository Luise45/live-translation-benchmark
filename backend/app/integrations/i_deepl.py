"""DeepL translation with one reusable client per streaming run."""

import os
import warnings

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
        self._glossary = None

    def use_glossary(
        self, entries: dict[str, str], *, source_language: str, target_language: str
    ) -> None:
        """Create a DeepL glossary for one language pair; later translations use it.

        Call it before the measurement starts, because it is one API request.
        close() deletes the glossary again.
        """
        if self._client is None:
            raise RuntimeError("DeepL translator is closed.")
        if not entries:
            return
        source, target = _base(source_language), _base(target_language)
        self._glossary = self._client.create_multilingual_glossary(
            f"benchmark {source}-{target}",
            [deepl.MultilingualGlossaryDictionaryEntries(source, target, entries)],
        )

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
            source_lang=_base(source_language).upper(),
            target_lang=target_language,
            glossary=self._glossary,
        )
        return result.text

    def warm_up(self) -> None:
        """Send a usage request to open the connection before measurement; translates no text."""
        if self._client is None:
            raise RuntimeError("DeepL translator is closed.")
        self._client.get_usage()

    def __enter__(self) -> "DeepLTranslationProvider":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Delete the glossary of this run and release the HTTP session.

        A failed deletion does not fail the turn, because the translation is already
        done; it is reported as a warning, as the glossary stays in the DeepL account.
        """
        if self._client is None:
            return
        try:
            if self._glossary is not None:
                self._client.delete_multilingual_glossary(self._glossary)
        except deepl.DeepLException as exc:
            warnings.warn(
                f"DeepL glossary could not be deleted ({type(exc).__name__}).",
                stacklevel=2,
            )
        finally:
            self._glossary = None
            self._client.close()
            self._client = None


def _base(language: str) -> str:
    """Base language code, e.g. "de" for "DE" or "en-US"."""
    return language.replace("_", "-").split("-")[0].lower()
