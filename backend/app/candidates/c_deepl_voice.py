"""
DeepL Voice API as a Speech-to-Speech benchmark candidate.

purpose:
connects the benchmark (core/interfaces.py) with the DeepL Voice integration
(integrations/i_deepl_voice.py). The file does four things:

1. Bring audio into the DeepL format (16 kHz, mono, PCM16 WAV)
2. Convert language codes (benchmark code -> DeepL code)
3. Call i_deepl_voice.translate()
4. Build the shared CandidateResult (+ cost from configs/prices/deepl_voice_s2s.yaml)

used by:
- benchmark/runner.py

uses:
- integrations/i_deepl_voice.py (API communication)
- benchmark/costs.py (price configuration)
- core/interfaces.py, core/models.py

does not contain:
- REST / WebSocket code (belongs in i_deepl_voice.py)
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

from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.core.interfaces import Candidate
from app.core.models import CandidateResult


MODEL = "deepl-voice-api"

# Format that i_deepl_voice.translate() expects
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPWIDTH = 2  # PCM16 = 2 bytes per sample

# Languages of the DeepL Voice API (source_language list in the docs).
SUPPORTED_LANGUAGES = {
    "ar", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr",
    "ga", "gl", "he", "hi", "hr", "hu", "id", "it", "ja", "ko", "lt", "lv", "ms",
    "mt", "nb", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "ta", "th", "tl",
    "tr", "uk", "vi", "zh",
}

_LANGUAGE_ALIASES = {
    "deu": "de", "ger": "de", "german": "de", "deutsch": "de",
    "eng": "en", "english": "en", "englisch": "en",
    "spa": "es", "spanish": "es", "spanisch": "es",
    "fra": "fr", "fre": "fr", "french": "fr", "französisch": "fr",
    "tur": "tr", "turkish": "tr", "türkisch": "tr",
    "ara": "ar", "arabic": "ar", "arabisch": "ar",
    "rus": "ru", "russian": "ru", "russisch": "ru",
    "ben": "bn", "bengali": "bn", "bangla": "bn", "bengalisch": "bn",
    "est": "et", "estonian": "et", "estnisch": "et",
    "nor": "nb", "no": "nb", "norwegian": "nb",
}


def to_deepl_language(code: str) -> str:
    """Examples: "de-DE" -> "de", "en_US" -> "en", "deu" -> "de", "German" -> "de"."""
    if not code or not code.strip():
        raise ValueError("Language code must not be empty")
    normalized = code.strip().lower().replace("_", "-")
    if normalized in _LANGUAGE_ALIASES:
        language = _LANGUAGE_ALIASES[normalized]
    else:
        primary = normalized.split("-")[0]
        language = _LANGUAGE_ALIASES.get(primary, primary)
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Language not supported by DeepL Voice: {code!r}")
    return language

def _read_wav_as_float(path: Path) -> tuple[np.ndarray, int, int]:
    """Reads a 16-bit PCM WAV as float32 in [-1, 1], already mono.

    Returns (samples, sample_rate, original_channels).
    """
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        sampwidth = audio.getsampwidth()
        rate = audio.getframerate()
        comptype = audio.getcomptype()
        raw = audio.readframes(audio.getnframes())

    if comptype != "NONE":
        raise ValueError(f"Compressed WAV ({comptype}) is not supported")
    if sampwidth != 2:
        raise ValueError("Only 16-bit PCM WAV is supported")
    if not raw:
        raise ValueError("Input recording is empty")

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:  # stereo -> mono (average of the channels)
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate, channels