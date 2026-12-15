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
    "ar",
    "bg",
    "bn",
    "ca",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "es",
    "et",
    "fi",
    "fr",
    "ga",
    "gl",
    "he",
    "hi",
    "hr",
    "hu",
    "id",
    "it",
    "ja",
    "ko",
    "lt",
    "lv",
    "ms",
    "mt",
    "nb",
    "nl",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "sv",
    "ta",
    "th",
    "tl",
    "tr",
    "uk",
    "vi",
    "zh",
}

_LANGUAGE_ALIASES = {
    "deu": "de",
    "ger": "de",
    "german": "de",
    "deutsch": "de",
    "eng": "en",
    "english": "en",
    "englisch": "en",
    "spa": "es",
    "spanish": "es",
    "spanisch": "es",
    "fra": "fr",
    "fre": "fr",
    "french": "fr",
    "französisch": "fr",
    "tur": "tr",
    "turkish": "tr",
    "türkisch": "tr",
    "ara": "ar",
    "arabic": "ar",
    "arabisch": "ar",
    "rus": "ru",
    "russian": "ru",
    "russisch": "ru",
    "ben": "bn",
    "bengali": "bn",
    "bangla": "bn",
    "bengalisch": "bn",
    "est": "et",
    "estonian": "et",
    "estnisch": "et",
    "nor": "nb",
    "no": "nb",
    "norwegian": "nb",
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


def prepare_audio(input_path: Path, work_dir: Path) -> tuple[Path, dict]:
    """Makes sure DeepL gets a 16 kHz / mono / PCM16 WAV.

    Returns (path for DeepL, info about the conversion).
    """
    with wave.open(str(input_path), "rb") as audio:
        params = (
            audio.getnchannels(),
            audio.getsampwidth(),
            audio.getframerate(),
            audio.getcomptype(),
        )
        if audio.getnframes() == 0:
            raise ValueError("Input recording is empty")

    if params == (TARGET_CHANNELS, TARGET_SAMPWIDTH, TARGET_SAMPLE_RATE, "NONE"):
        return input_path, {
            "converted": False,
            "original_sample_rate": TARGET_SAMPLE_RATE,
            "original_channels": TARGET_CHANNELS,
        }

    samples, rate, channels = _read_wav_as_float(input_path)

    if rate != TARGET_SAMPLE_RATE:
        # Polyphase resampling with anti-aliasing filter, e.g. 24k -> 16k: up=2, down=3
        g = gcd(rate, TARGET_SAMPLE_RATE)
        samples = resample_poly(samples, TARGET_SAMPLE_RATE // g, rate // g)

    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")

    converted_path = Path(work_dir) / "input_16k_mono.wav"
    with wave.open(str(converted_path), "wb") as out:
        out.setnchannels(TARGET_CHANNELS)
        out.setsampwidth(TARGET_SAMPWIDTH)
        out.setframerate(TARGET_SAMPLE_RATE)
        out.writeframes(pcm16.tobytes())

    return converted_path, {
        "converted": True,
        "original_sample_rate": rate,
        "original_channels": channels,
    }


def calculate_candidate_costs(
    input_duration_s: float, price_config: dict | None
) -> dict | None:
    """DeepL bills the minutes of source audio (one stage "s2s")."""
    if not price_config:
        return None
    usage = {"s2s": {"audio_seconds": input_duration_s}}
    return calculate_costs(usage, price_config)


def _wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def _load_env() -> None:
    """Loads the first .env found in this folder or a parent folder."""
    here = Path(__file__).resolve()
    for directory in (here.parent, *here.parents):
        if (directory / ".env").is_file():
            load_dotenv(directory / ".env", override=False)
            return


class DeepLVoiceCandidate(Candidate):
    """DeepL Voice API as a Speech-to-Speech candidate."""

    name = "deepl_voice_s2s"
    provider = "deepl"
    architecture = "s2s"

    def __init__(self) -> None:
        _load_env()
        self.price_config = load_price_config(self.name)

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        # import here, so the runner can list candidates without websocket-client
        from app.integrations import i_deepl_voice

        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # 2. language codes (checked before any API call)
        deepl_source = to_deepl_language(source_language)
        deepl_target = to_deepl_language(target_language)

        with tempfile.TemporaryDirectory(prefix="c_deepl_voice_") as tmp:
            work_dir = Path(tmp)

            # 1. Audio -> 16 kHz mono PCM16
            prepared_path, conversion = prepare_audio(audio_path, work_dir)
            input_duration_s = _wav_duration_s(prepared_path)
            output_path = work_dir / "translated.wav"

            # 3. Call the integration and measure the time
            start = time.perf_counter()
            source_transcript, translated_transcript, latency = i_deepl_voice.translate(
                prepared_path,
                output_path,
                deepl_source,
                deepl_target,
            )
            total_ms = (time.perf_counter() - start) * 1000.0

            translated_audio = output_path.read_bytes()
            output_duration_s = _wav_duration_s(output_path)

        # 4. cost from the price config and the shared result
        costs = calculate_candidate_costs(input_duration_s, self.price_config)
        return CandidateResult(
            provider=self.provider,
            architecture=self.architecture,
            source_language=deepl_source,
            target_language=deepl_target,
            source_transcript=(source_transcript or "").strip() or None,
            translated_transcript=(translated_transcript or "").strip() or None,
            translated_audio=translated_audio,
            time_to_first_audio_ms=latency.get("first_audio_latency_ms"),
            total_processing_time_ms=round(total_ms, 1),
            candidate=self.name,
            model=MODEL,
            input_audio_duration_s=round(input_duration_s, 3),
            output_audio_duration_s=round(output_duration_s, 3),
            output_sample_rate=i_deepl_voice.OUTPUT_SAMPLE_RATE,
            cost_usd=total_usd(costs) if costs else None,
            metadata={
                "audio_conversion": conversion,
                "latency": latency,
                "requested_source_language": source_language,
                "requested_target_language": target_language,
                "usage": {"s2s": {"audio_seconds": round(input_duration_s, 3)}},
                "costs": costs,
            },
        )
