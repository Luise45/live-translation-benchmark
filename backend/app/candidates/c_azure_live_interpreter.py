"""Microsoft Azure Live Interpreter as a speech-to-speech benchmark candidate.

Converts the input to 16 kHz mono PCM16, streams it in real time and returns the
translated speech as a WAV file. time_to_first_audio_ms ends at the first
non-silent audio chunk, like the OpenAI candidate.
"""

from io import BytesIO
from math import gcd
import os
from pathlib import Path
import time
import wave

import numpy as np
from dotenv import load_dotenv
from scipy.signal import resample_poly

from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.candidates.c_openai import _read_wav_as_float
from app.core.interfaces import Candidate
from app.core.models import CandidateResult

INPUT_SAMPLE_RATE = 16000


def _load_env() -> None:
    """Load the nearest .env file; variables already set in the shell take precedence."""
    here = Path(__file__).resolve()
    for directory in (here.parent, *here.parents):
        if (directory / ".env").is_file():
            load_dotenv(directory / ".env", override=False)
            return


def to_pcm16_16k(audio_path: Path) -> tuple[bytes, float]:
    """Read a PCM WAV file and return mono 16 kHz PCM16 bytes and the input duration."""
    samples, rate, _ = _read_wav_as_float(audio_path)
    duration = len(samples) / rate
    if rate != INPUT_SAMPLE_RATE:
        divisor = gcd(rate, INPUT_SAMPLE_RATE)
        samples = resample_poly(samples, INPUT_SAMPLE_RATE // divisor, rate // divisor)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    return pcm, duration


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(pcm)
    return buffer.getvalue()


def voice_for(target_language: str) -> str:
    """Voice for the target language: AZURE_SPEECH_VOICE_<LANG>, then AZURE_SPEECH_VOICE, then personal-voice."""
    language = target_language.strip().replace("_", "-").split("-")[0].upper()
    return ((os.getenv(f"AZURE_SPEECH_VOICE_{language}") or "").strip()
            or (os.getenv("AZURE_SPEECH_VOICE") or "").strip()
            or "personal-voice")


class AzureLiveInterpreterCandidate(Candidate):
    name = "azure_live_interpreter"
    provider = "azure"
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
        from app.integrations import i_azure_live_interpreter

        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        key = (os.getenv("AZURE_SPEECH_KEY") or "").strip()
        endpoint = (os.getenv("AZURE_SPEECH_ENDPOINT") or "").strip()
        if not key:
            raise RuntimeError("Missing environment variable: AZURE_SPEECH_KEY")
        if not endpoint:
            raise RuntimeError("Missing environment variable: AZURE_SPEECH_ENDPOINT")
        voice = voice_for(target_language)

        pcm, input_duration_s = to_pcm16_16k(audio_path)
        start = time.perf_counter()
        raw = i_azure_live_interpreter.translate(
            pcm, target_language, key=key, endpoint=endpoint, voice_name=voice,
        )
        total_ms = (time.perf_counter() - start) * 1000.0

        timing = raw["timing"]

        def since_input(event: str) -> float | None:
            if timing[event] is None or timing["input_start"] is None:
                return None
            return (timing[event] - timing["input_start"]) * 1000.0

        rate = raw["output_sample_rate"]
        translated_audio = pcm_to_wav(raw["audio_pcm16"], rate) if raw["audio_pcm16"] else None
        output_duration_s = len(raw["audio_pcm16"]) / 2 / rate if translated_audio else None

        # Usage as billed by Azure: audio sent to and audio received from the service.
        usage = {
            "input_audio": {"audio_seconds": input_duration_s},
            "output_audio": {"audio_seconds": output_duration_s or 0.0},
        }
        costs = calculate_costs(usage, self.price_config) if self.price_config else None

        return CandidateResult(
            provider=self.provider,
            architecture=self.architecture,
            source_language=source_language,
            target_language=raw["target_language"],
            source_transcript=raw["source_transcript"].strip() or None,
            translated_transcript=raw["translated_transcript"].strip() or None,
            translated_audio=translated_audio,
            time_to_first_audio_ms=since_input("first_audible_audio"),
            total_processing_time_ms=total_ms,
            candidate=self.name,
            model="azure-speech-live-interpreter",
            input_audio_duration_s=input_duration_s,
            output_audio_duration_s=output_duration_s,
            output_sample_rate=rate if translated_audio else None,
            cost_usd=total_usd(costs) if costs else None,
            metadata={
                "ttfa_basis": "input_send_start_to_first_non_silent_audio_chunk",
                "time_to_first_chunk_ms": since_input("first_audio"),
                "completion_lag_ms": (
                    (timing["last_audio"] - timing["input_end"]) * 1000.0
                    if timing["last_audio"] is not None and timing["input_end"] is not None else None
                ),
                "detected_source_languages": raw["detected_source_languages"],
                "requested_source_language": source_language,
                "requested_target_language": target_language,
                "voice": voice,
                "audio_chunks": raw["audio_chunks"],
                "usage": usage,
                "costs": costs,
            },
        )
