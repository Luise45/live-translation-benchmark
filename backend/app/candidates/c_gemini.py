"""
Google Gemini 3.5 Live Translate as a Speech-to-Speech benchmark candidate.

purpose:
connects the benchmark (core/interfaces.py) with the Gemini integration
(integrations/i_gemini.py). The file does four things:

1. Bring audio into the Gemini format (16 kHz, mono, PCM16 WAV)
2. Convert language codes (benchmark code -> BCP-47 code)
3. Call i_gemini.translate()
4. Build the shared CandidateResult (+ cost from the price config)

used by:
- benchmark/runner.py

uses:
- integrations/i_gemini.py (API communication)
- core/interfaces.py, core/models.py

does not contain:
- WebSocket / API code (belongs in i_gemini.py)
- scoring
"""

import tempfile
import time
import wave
from math import gcd
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from scipy.signal import resample_poly

from app.core.interfaces import Candidate, CandidateResult


MODEL = "gemini-3.5-live-translate-preview"

# Format that i_gemini.translate() expects
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPWIDTH = 2  # PCM16 = 2 bytes per sample

# ---------------------------------------------------------------------------
# Price configuration (status Dec 2026, please check before reporting:
# https://ai.google.dev/gemini-api/docs/pricing)
# Billing is per audio token: 25 tokens per second of audio,
# input and output are billed separately.
# ---------------------------------------------------------------------------
PRICING = {
    "input_usd_per_1m_tokens": 3.50,
    "output_usd_per_1m_tokens": 21.00,
    "audio_tokens_per_second": 25,
}

# Benchmark code / name -> BCP-47 code. Gemini supports 70+ languages,
# so we only normalise here and do not keep a fixed list.
_LANGUAGE_ALIASES = {
    "deu": "de", "ger": "de", "german": "de", "deutsch": "de",
    "eng": "en", "english": "en", "englisch": "en",
    "spa": "es", "spanish": "es", "spanisch": "es",
    "fra": "fr", "fre": "fr", "french": "fr", "französisch": "fr",
    "tur": "tr", "turkish": "tr", "türkisch": "tr",
    "ara": "ar", "arabic": "ar", "arabisch": "ar",
}


def to_gemini_language(code: str) -> str:
    """Examples: "de-DE" -> "de", "en_US" -> "en", "deu" -> "de", "German" -> "de"."""
    if not code or not code.strip():
        raise ValueError("Language code must not be empty")
    normalized = code.strip().lower().replace("_", "-")
    if normalized in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[normalized]
    primary = normalized.split("-")[0]
    primary = _LANGUAGE_ALIASES.get(primary, primary)
    if len(primary) != 2 or not primary.isalpha():
        raise ValueError(f"Unknown language code: {code!r}")
    return primary