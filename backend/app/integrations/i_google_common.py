# Helper for Google Cloud STT and TTS: project ID, BCP-47 language codes, etc.
# Google need the language codes in BCP-47 format. So de-DE, not just de.
# For Google cloud project ID https://cloud.google.com/resource-manager/docs/creating-managing-projects#identifying_projects
import os
import re

import google.auth

# BCP-47-Code fuer Speech-to-Text und Text-to-Speech
LANG_MAP = {
    "de": "de-DE",
    "en": "en-US",
    "fr": "fr-FR",
    "it": "it-IT",
    "es": "es-ES",
    "pl": "pl-PL",
    "bg": "bg-BG",
    "ar": "ar-XA",
    "bn": "bn-IN",
    "et": "et-EE",
    "ru": "ru-RU",
    "tr": "tr-TR",
}


# The project ID is needed for Google Cloud STT and TTS. It can be found in env.
def default_project() -> str:
    project = os.getenv("GOOGLE_CLOUD_PROJECT") or google.auth.default()[1]
    if not project:
        raise RuntimeError("No Project ID found")
    return project


def normalize_language(language: str) -> str:
    # Normalize a language code to a simple form, e.g. 'de-DE' -> 'de', 'en-us' -> 'en'
    code = language.strip().replace("_", "-").lower()
    if not re.fullmatch(r"[a-z]{2,3}(?:-[a-z]{2})?", code):
        raise ValueError("Expected a language code such as de, ru or en-US.")
    return code


# Convert a language code to correct format
def to_bcp47(language: str) -> str:
    code = normalize_language(language)
    if "-" in code:
        lang, region = code.split("-")
        return f"{lang}-{region.upper()}"
    return LANG_MAP.get(code, code)


def short_code(language: str) -> str:
    return normalize_language(language).split("-")[0]


# Close the Google client, ignoring any exceptions. Useful for cleanup.
def close_client(client) -> None:
    try:
        client.transport.close()
    except Exception:
        pass
