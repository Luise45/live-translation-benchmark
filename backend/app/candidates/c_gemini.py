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

from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.benchmark.glossary import Glossary, GlossarySupport, prompt_instruction
from app.core.interfaces import Candidate, CandidateResult

MODEL = "gemini-3.5-live-translate-preview"

# Format that i_gemini.translate() expects
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPWIDTH = 2  # PCM16 = 2 bytes per sample

# Prices are in benchmark/configs/prices/gemini_s2s.yaml (like all candidates).
# Gemini bills audio as tokens: input and output separately.
DEFAULT_AUDIO_TOKENS_PER_SECOND = 25

# Benchmark code / name -> BCP-47 code. Gemini supports 70+ languages,
# so we only normalise here and do not keep a fixed list.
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
    """Makes sure Gemini gets a 16 kHz / mono / PCM16 WAV.

    Returns (path for Gemini, info about the conversion).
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


def build_usage(
    input_duration_s: float, billed_output_s: float, price_config: dict
) -> dict:
    """Audio seconds -> audio tokens per stage, as Gemini bills them."""
    usage = {}
    for stage, seconds in (
        ("input_audio", input_duration_s),
        ("output_audio", billed_output_s),
    ):
        tokens_per_s = price_config["stages"][stage].get(
            "audio_tokens_per_second", DEFAULT_AUDIO_TOKENS_PER_SECOND
        )
        usage[stage] = {"audio_seconds": seconds, "tokens": seconds * tokens_per_s}
    return usage


def estimate_cost_usd(
    input_duration_s: float, billed_output_s: float, price_config: dict | None
) -> tuple[float | None, dict | None]:
    """Cost from the price config. Returns (total USD, cost details per stage)."""
    if not price_config:
        return None, None
    usage = build_usage(input_duration_s, billed_output_s, price_config)
    costs = calculate_costs(usage, price_config)
    total = total_usd(costs)
    return (round(total, 6) if total is not None else None), costs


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


class GeminiCandidate(Candidate):
    """Google Gemini 3.5 Live Translate as a Speech-to-Speech candidate."""

    name = "gemini_s2s"
    provider = "google"
    architecture = "s2s"
    # Live Translate has no glossary; translation terms go into the system instruction.
    glossary_support = GlossarySupport(translation=True, translation_via_prompt=True)

    def __init__(self) -> None:
        _load_env()
        self.price_config = load_price_config(self.name)
        self.glossary: Glossary | None = None

    def set_glossary(self, glossary: Glossary) -> None:
        """Use the glossary term pairs for every following turn."""
        self.glossary = glossary

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        # import here, so the runner can list candidates without websocket-client
        from app.integrations import i_gemini

        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # 2. Gemini detects the source language itself; we only normalise it
        gemini_source = to_gemini_language(source_language)
        gemini_target = to_gemini_language(target_language)
        pairs = (
            self.glossary.pairs_for(gemini_source, gemini_target)
            if self.glossary
            else []
        )
        instruction = prompt_instruction(pairs)

        with tempfile.TemporaryDirectory(prefix="c_gemini_") as tmp:
            work_dir = Path(tmp)

            # 1. Audio -> 16 kHz mono PCM16
            prepared_path, conversion = prepare_audio(audio_path, work_dir)
            input_duration_s = _wav_duration_s(prepared_path)
            output_path = work_dir / "translated.wav"

            # 3. Call the integration and measure the time
            start = time.perf_counter()
            source_transcript, translated_transcript, latency = i_gemini.translate(
                prepared_path,
                output_path,
                gemini_target,
                system_instruction=instruction,
            )
            total_ms = (time.perf_counter() - start) * 1000.0
            # fair comparison: do not count the idle wait at the end
            # (OpenAI sends session.closed, Gemini has no end event)
            total_ms = max(0.0, total_ms - (latency.get("idle_wait_ms") or 0.0))

            translated_audio = output_path.read_bytes()
            output_duration_s = _wav_duration_s(output_path)
            # Gemini bills all audio it sent, also the silence we cut off
            billed_output_s = latency.get("received_output_seconds", output_duration_s)

        cost_usd, costs = estimate_cost_usd(
            input_duration_s, billed_output_s, self.price_config
        )

        # 4. Build the shared result
        return CandidateResult(
            provider=self.provider,
            architecture=self.architecture,
            source_language=gemini_source,
            target_language=gemini_target,
            source_transcript=(source_transcript or "").strip() or None,
            translated_transcript=(translated_transcript or "").strip() or None,
            translated_audio=translated_audio,
            time_to_first_audio_ms=latency.get("first_audio_latency_ms"),
            total_processing_time_ms=round(total_ms, 1),
            candidate=self.name,
            model=MODEL,
            input_audio_duration_s=round(input_duration_s, 3),
            output_audio_duration_s=round(output_duration_s, 3),
            output_sample_rate=i_gemini.OUTPUT_SAMPLE_RATE,
            cost_usd=cost_usd,
            metadata={
                "audio_conversion": conversion,
                "latency": latency,
                "requested_source_language": source_language,
                "requested_target_language": target_language,
                "glossary_translation_terms": len(pairs),
                "system_instruction": instruction,
                "costs": costs,
            },
        )
