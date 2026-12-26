# Google Cloud Translation Advanced (NMT) integration, Advanced (v3), translate_text.
# Documentation: https://aylinbuekuelmez.github.io/vier-live-translation-docs/phase-1-modellrecherche/google-cloud/

# language codes are done without region (de-DE → de). Defined in google_common.

import os

from google.api_core.client_options import ClientOptions
from google.cloud import translate_v3 as translate

from app.integrations.i_google_common import close_client, default_project, short_code


class GoogleTranslationProvider:
    name = "google_translate"

    # Sets up the provider: europe-west location, edpoint..
    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        endpoint: str | None = None,
        # ID of a glossary created in the same project and location (see README).
        glossary_id: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:

        # Initialize the GoogleTranslate class with project, location, endpoint, glossary_id, and timeout.
        self.project = project or default_project()
        self.location = location or os.getenv(
            "GOOGLE_TRANSLATE_LOCATION", "europe-west1"
        )
        default_endpoint = (
            "translate.googleapis.com"
            if self.location == "global"
            else "translate-eu.googleapis.com"
        )
        # If no endpoint is provided, use the default endpoint based on the location.
        endpoint = endpoint or os.getenv("GOOGLE_TRANSLATE_ENDPOINT", default_endpoint)
        self.timeout = timeout_seconds
        self.client = translate.TranslationServiceClient(
            client_options=ClientOptions(api_endpoint=endpoint)
        )
        self.parent = f"projects/{self.project}/locations/{self.location}"
        self.glossary_id = (glossary_id or "").strip() or None
        self.glossary = (
            f"{self.parent}/glossaries/{self.glossary_id}" if self.glossary_id else None
        )
        # closes client with help of google common

    def close(self) -> None:
        close_client(self.client)

    # warm up call with just Hello, since in that first call we have connection setup and authentication which would affect the lateny measurement.
    def warm_up(self) -> None:
        # Without the glossary, because its languages may not include en and de.
        self.translate(
            "Hello", source_language="en", target_language="de", use_glossary=False
        )

    # Translate text from source language to target language
    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
        use_glossary: bool = True,
    ) -> str:
        # if the text is empty return without call
        if not text.strip():
            return ""

        request = {
            "parent": self.parent,
            "contents": [text],
            "mime_type": "text/plain",
            "source_language_code": short_code(source_language),
            "target_language_code": short_code(target_language),
        }
        # With a glossary, Google returns the glossary result in glossary_translations.
        glossary = self.glossary if use_glossary else None
        # ignore_case: a term also matches at the start of a sentence ("Plan change").
        if glossary:
            request["glossary_config"] = {"glossary": glossary, "ignore_case": True}
        response = self.client.translate_text(request=request, timeout=self.timeout)
        translations = (
            response.glossary_translations if glossary else response.translations
        )
        return " ".join(t.translated_text for t in translations)
