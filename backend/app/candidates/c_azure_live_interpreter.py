"""Microsoft Azure Live Interpreter as a speech-to-speech benchmark candidate.

Converts the input to 16 kHz mono PCM16, streams it in real time and returns the
translated speech as a WAV file. time_to_first_audio_ms ends at the first
non-silent audio chunk, like the OpenAI candidate.
"""

import os
import time
import wave
from io import BytesIO
from math import gcd
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from scipy.signal import resample_poly

from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.benchmark.glossary import Glossary, GlossarySupport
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


def _primary_language(language: str) -> str:
    return language.strip().replace("_", "-").split("-")[0].lower()


def voice_for(target_language: str) -> str:
    """Standard voice for the target language: AZURE_SPEECH_VOICE_<LANG>, then AZURE_SPEECH_VOICE."""
    variable = f"AZURE_SPEECH_VOICE_{_primary_language(target_language).upper()}"
    voice = (os.getenv(variable) or "").strip() or (
        os.getenv("AZURE_SPEECH_VOICE") or ""
    ).strip()
    if not voice:
        raise RuntimeError(
            f"Missing environment variable: {variable} or AZURE_SPEECH_VOICE"
        )
    if voice == "personal-voice":
        # The price config uses the standard voice output price; personal voice is billed higher.
        raise RuntimeError(
            "personal-voice is not supported; set a standard voice such as de-DE-KatjaNeural."
        )
    return voice


def source_language_mismatch(requested: str, detected: list[str]) -> bool | None:
    """True if any detected language differs from the requested one; None if nothing was detected."""
    if not detected:
        return None
    return any(
        _primary_language(language) != _primary_language(requested)
        for language in detected
    )


class AzureLiveInterpreterCandidate(Candidate):
    name = "azure_live_interpreter"
    provider = "azure"
    architecture = "s2s"
    # Recognition only: Live Interpreter has a phrase list but no translation glossary.
    glossary_support = GlossarySupport(stt=True)

    def __init__(self) -> None:
        _load_env()
        self.price_config = load_price_config(self.name)
        self.glossary: Glossary | None = None

    def set_glossary(self, glossary: Glossary) -> None:
        """Use the glossary terms for every following turn; check the size limit first."""
        from app.integrations import i_azure_live_interpreter

        languages = {language for entry in glossary.entries for language in entry}
        for language in sorted(languages):
            i_azure_live_interpreter.check_phrase_list(glossary.terms_for(language))
        self.glossary = glossary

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
        # The source language is detected by the service; the terms follow the metadata.
        terms = (
            self.glossary.terms_for(_primary_language(source_language))
            if self.glossary
            else []
        )

        pcm, input_duration_s = to_pcm16_16k(audio_path)
        start = time.perf_counter()
        raw = i_azure_live_interpreter.translate(
            pcm,
            target_language,
            key=key,
            endpoint=endpoint,
            voice_name=voice,
            phrases=terms,
        )
        total_ms = (time.perf_counter() - start) * 1000.0

        timing = raw["timing"]

        def since_input(event: str) -> float | None:
            if timing[event] is None or timing["input_start"] is None:
                return None
            return (timing[event] - timing["input_start"]) * 1000.0

        rate = raw["output_sample_rate"]
        translated_audio = (
            pcm_to_wav(raw["audio_pcm16"], rate) if raw["audio_pcm16"] else None
        )
        output_duration_s = (
            len(raw["audio_pcm16"]) / 2 / rate if translated_audio else None
        )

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
            target_language=target_language,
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
                    if timing["last_audio"] is not None
                    and timing["input_end"] is not None
                    else None
                ),
                "detected_source_languages": raw["detected_source_languages"],
                "requested_source_language": source_language,
                "source_language_mismatch": source_language_mismatch(
                    source_language, raw["detected_source_languages"]
                ),
                "requested_target_language": target_language,
                "service_target_language": raw["target_language"],
                "voice": voice,
                "glossary_stt_terms": len(terms),
                "audio_chunks": raw["audio_chunks"],
                "audio_chunks_after_stop": raw["audio_chunks_after_stop"],
                "output_chunk_formats": raw["output_chunk_formats"],
                "usage": usage,
                "costs": costs,
            },
        )
