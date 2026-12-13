# Google Cloud Translation Advanced (NMT) integration, Advanced (v3), translate_text.
# Documentation: https://aylinbuekuelmez.github.io/vier-live-translation-docs/phase-1-modellrecherche/google-cloud/ 

# language codes are done without region (de-DE → de). Defined in google_common. 

import os
from google.api_core.client_options import ClientOptions
from google.cloud import translate_v3 as translate
from app.integrations.i_google_common import close_client, default_project, short_code
import google.auth

def _short(code: str) -> str:
    return code.split("-")[0].lower()

def _default_project() -> str:
    # project id form environment variable
    project = os.getenv("GOOGLE_CLOUD_PROJECT") or google.auth.default()[1]
    if not project:
        raise RuntimeError(
            "Google Cloud project ID not found"
        )
    return project

class GoogleTranslationProvider:
    name = "google_translate"
    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        endpoint: str | None = None,
        glossary_id: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
    
        # Initialize the GoogleTranslate class with project, location, endpoint, glossary_id, and timeout.
        self.project = project or _default_project()
        self.location = location or os.getenv("GOOGLE_TRANSLATE_LOCATION", "europe-west1")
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
        self.glossary = (
            f"{self.parent}/glossaries/{glossary_id}" if glossary_id else None
        )
    def close(self) -> None:
        close_client(self.client)

    def warm_up(self) -> None:
        # connection and authentication before first request
        self.translate("Hello", source_language="en", target_language="de")

    # Translate text from source language to target language
    def translate(self, text: str, source_language: str, target_language: str) -> str:
        if not text.strip():
            return ""  

        request = {
            "parent": self.parent,
            "contents": [text],
            "mime_type": "text/plain",
            "source_language_code": short_code(source_language),
            "target_language_code": short_code(target_language),
        }
        # If a glossary is provided, add it to the request. !Currently we dont use the glossaries yet.
        if self.glossary:
            request["glossary_config"] = {"glossary": self.glossary}
        response = self.client.translate_text(request=request, timeout=self.timeout)
        translations = (
            response.glossary_translations if self.glossary else response.translations
        )
        return " ".join(t.translated_text for t in translations)