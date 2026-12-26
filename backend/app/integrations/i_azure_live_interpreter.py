"""Azure AI Speech Live Interpreter: streaming speech-to-speech translation.

The source language is detected automatically; only the target language is set.
Input is 16 kHz mono PCM16, pushed in real time. Translated audio arrives through
the synthesizing event and is collected as PCM16.
"""

import threading
import time
import wave
from array import array
from collections.abc import Callable
from io import BytesIO

from app.integrations.i_openai import SILENCE_PEAK

INPUT_SAMPLE_RATE = 16000
DEFAULT_OUTPUT_SAMPLE_RATE = 16000
CHUNK_MS = 100
# Character limit of a phrase list in real-time recognition (Azure Speech documentation).
MAX_PHRASE_LIST_CHARS = 70_000
TARGET_LANGUAGE_MAP = {"zh": "zh-Hans"}


def _sdk():
    """Import the Speech SDK only when a translation runs."""
    import azure.cognitiveservices.speech as speechsdk

    return speechsdk


def _is_audible(pcm: bytes) -> bool:
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
    return bool(samples) and max(abs(sample) for sample in samples) >= SILENCE_PEAK


def _pcm_from_chunk(chunk: bytes) -> tuple[bytes, int]:
    """Return PCM16 samples and sample rate; chunks may be WAV files or raw PCM16."""
    if chunk[:4] == b"RIFF":
        with wave.open(BytesIO(chunk), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth()) != (1, 2):
                raise ValueError("Expected mono PCM16 audio from Live Interpreter.")
            return audio.readframes(audio.getnframes()), audio.getframerate()
    return chunk, DEFAULT_OUTPUT_SAMPLE_RATE


def check_phrase_list(phrases: list[str]) -> None:
    """Raise ValueError if the phrases exceed the character limit of a phrase list."""
    characters = sum(len(phrase) for phrase in phrases)
    if characters > MAX_PHRASE_LIST_CHARS:
        raise ValueError(
            f"A phrase list allows at most {MAX_PHRASE_LIST_CHARS} characters, "
            f"got {characters}."
        )


def target_language_code(language: str) -> str:
    code = language.strip().replace("_", "-").split("-")[0].lower()
    return TARGET_LANGUAGE_MAP.get(code, code)


def translate(
    pcm16_16k: bytes,
    target_language: str,
    *,
    key: str,
    endpoint: str,
    voice_name: str,
    timeout_seconds: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    phrases: list[str] | None = None,
) -> dict:
    """Stream mono 16 kHz PCM16 in real time and return transcripts, audio and timings.

    phrases are glossary terms for recognition; they are added as a phrase list.
    """
    if not pcm16_16k or len(pcm16_16k) % 2:
        raise ValueError("Expected non-empty mono PCM16 input.")
    phrases = [phrase.strip() for phrase in phrases or [] if phrase.strip()]
    check_phrase_list(phrases)
    speechsdk = _sdk()
    target = target_language_code(target_language)

    config = speechsdk.translation.SpeechTranslationConfig(
        subscription=key, endpoint=endpoint
    )
    config.add_target_language(target)
    config.voice_name = voice_name
    auto_detect = speechsdk.languageconfig.AutoDetectSourceLanguageConfig()
    stream_format = speechsdk.audio.AudioStreamFormat(
        samples_per_second=INPUT_SAMPLE_RATE, bits_per_sample=16, channels=1
    )
    stream = speechsdk.audio.PushAudioInputStream(stream_format=stream_format)
    recognizer = speechsdk.translation.TranslationRecognizer(
        translation_config=config,
        audio_config=speechsdk.audio.AudioConfig(stream=stream),
        auto_detect_source_language_config=auto_detect,
    )
    if phrases:
        phrase_list = speechsdk.PhraseListGrammar.from_recognizer(recognizer)
        for phrase in phrases:
            phrase_list.addPhrase(phrase)

    source_parts: list[str] = []
    target_parts: list[str] = []
    detected_languages: list[str] = []
    audio_parts: list[bytes] = []
    output_rates: set[int] = set()
    chunk_formats: set[str] = set()
    chunks_after_stop = 0
    timing = {
        "input_start": None,
        "input_end": None,
        "first_audio": None,
        "first_audible_audio": None,
        "last_audio": None,
    }
    errors: list[str] = []
    stopped = threading.Event()

    def on_recognized(event) -> None:
        result = event.result
        if result.reason != speechsdk.ResultReason.TranslatedSpeech:
            return
        if result.text:
            source_parts.append(result.text)
        translated = result.translations.get(target) if result.translations else None
        if translated:
            target_parts.append(translated)
        detected = result.properties.get(
            speechsdk.PropertyId.SpeechServiceConnection_AutoDetectSourceLanguageResult
        )
        if detected:
            detected_languages.append(detected)

    def on_synthesizing(event) -> None:
        nonlocal chunks_after_stop
        chunk = event.result.audio
        if not chunk:
            return
        received_at = time.perf_counter()
        pcm, rate = _pcm_from_chunk(chunk)
        if not pcm:
            return
        # Audio that arrives after the session end signal shows whether the output may be cut off.
        # Chunks after stop_continuous_recognition are not received, so this is a lower bound.
        if stopped.is_set():
            chunks_after_stop += 1
        chunk_formats.add("wav" if chunk[:4] == b"RIFF" else "raw")
        output_rates.add(rate)
        audio_parts.append(pcm)
        if timing["first_audio"] is None:
            timing["first_audio"] = received_at
        if timing["first_audible_audio"] is None and _is_audible(pcm):
            timing["first_audible_audio"] = received_at
        timing["last_audio"] = received_at

    def on_canceled(event) -> None:
        if event.reason == speechsdk.CancellationReason.Error:
            # Keep the error code only; details can contain request data.
            errors.append(str(getattr(event, "error_code", "unknown")))
        stopped.set()

    recognizer.recognized.connect(on_recognized)
    recognizer.synthesizing.connect(on_synthesizing)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(lambda event: stopped.set())

    recognizer.start_continuous_recognition_async().get()
    try:
        chunk_bytes = INPUT_SAMPLE_RATE * 2 * CHUNK_MS // 1000
        timing["input_start"] = time.perf_counter()
        deadline = timing["input_start"]
        for offset in range(0, len(pcm16_16k), chunk_bytes):
            if stopped.is_set():
                break
            chunk = pcm16_16k[offset : offset + chunk_bytes]
            # Wait until the chunk has been spoken before sending it, like real-time input.
            deadline += len(chunk) / (INPUT_SAMPLE_RATE * 2)
            sleep(max(0.0, deadline - time.perf_counter()))
            stream.write(chunk)
        timing["input_end"] = time.perf_counter()
        stream.close()
        if not stopped.wait(timeout_seconds):
            raise TimeoutError("Live Interpreter did not finish within the timeout.")
    finally:
        recognizer.stop_continuous_recognition_async().get()

    if errors:
        raise RuntimeError(f"Live Interpreter failed ({errors[0]}).")
    if len(output_rates) > 1:
        raise ValueError("Live Interpreter returned audio with different sample rates.")

    return {
        "source_transcript": " ".join(source_parts),
        "translated_transcript": " ".join(target_parts),
        "detected_source_languages": detected_languages,
        "target_language": target,
        "audio_pcm16": b"".join(audio_parts),
        "output_sample_rate": output_rates.pop() if output_rates else None,
        "audio_chunks": len(audio_parts),
        "audio_chunks_after_stop": chunks_after_stop,
        "output_chunk_formats": sorted(chunk_formats),
        "timing": timing,
    }
