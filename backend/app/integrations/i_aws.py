"""AWS service adapters for the streaming cascade"""

import asyncio
import sys
import time
import wave
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from app.core.audio_polly import pcm_to_wav
from app.core.models import STTSegment
from app.core.pcm16_to_mono import to_mono

MAX_TRANSLATE_TEXT_BYTES = 10_000

POLLY_SAMPLE_RATE = 16000
POLLY_CHUNK_BYTES = 3200
MAX_POLLY_TEXT_CHARACTERS = 3000

TRANSCRIBE_CHUNK_MS = 100
TRANSCRIBE_MIN_SAMPLE_RATE_HZ = 8_000
TRANSCRIBE_MAX_SAMPLE_RATE_HZ = 48_000

TRANSCRIBE_TIMEOUT_MARGIN_SECONDS = 20
TRANSCRIBE_CANCEL_CHECK_SECONDS = 0.05

# defaults for source languages without a regional code
TRANSCRIBE_DEFAULT_LANGUAGE_CODES = {
    "ar": "ar-SA",
    "bg": "bg-BG",
    "bn": "bn-IN",
    "de": "de-DE",
    "en": "en-US",
    "es": "es-ES",
    "et": "et-ET",
    "fr": "fr-FR",
    "it": "it-IT",
    "pl": "pl-PL",
    "ru": "ru-RU",
    "tr": "tr-TR",
}

# keep an explicitly requested variant, such as "en-GB", instead of using "en-US"
TRANSCRIBE_LANGUAGE_VARIANTS = (
    "ar-AE",
    "de-CH",
    "en-AU",
    "en-GB",
    "es-MX",
    "es-US",
    "fr-CA",
)

TRANSCRIBE_LANGUAGE_ALIASES = {
    # AWS uses et-ET for streaming and et-EE for batch transcription
    "et-ee": "et-ET",
    # use modern standard Arabic for these project codes
    "ar-xa": "ar-SA",
    "arb": "ar-SA",
}

TRANSLATE_LANGUAGE_CODES = frozenset(
    {
        "ar",
        "bg",
        "bn",
        "de",
        "en",
        "es",
        "et",
        "fr",
        "it",
        "pl",
        "ru",
        "tr",
        "es-MX",
        "fr-CA",
    }
)

TRANSLATE_LANGUAGE_ALIASES = {
    "ar-xa": "ar",
    "ar-sa": "ar",
    "ar-ae": "ar",
    "arb": "ar",
    "bg-bg": "bg",
    "bn-in": "bn",
    "de-de": "de",
    "de-ch": "de",
    "en-us": "en",
    "en-gb": "en",
    "en-au": "en",
    "es-es": "es",
    "es-us": "es",
    "es-mx": "es-MX",
    "et-ee": "et",
    "et-et": "et",
    "fr-fr": "fr",
    "fr-ca": "fr-CA",
    "it-it": "it",
    "pl-pl": "pl",
    "ru-ru": "ru",
    "tr-tr": "tr",
}


def translate_language_code(language: str) -> str:
    """Resolve a configured language to an Amazon Translate language code."""

    normalized_code = language.strip().replace("_", "-").lower()

    aws_code = TRANSLATE_LANGUAGE_ALIASES.get(
        normalized_code,
        normalized_code,
    )

    if aws_code not in TRANSLATE_LANGUAGE_CODES:
        raise ValueError(
            f"Unsupported or not configured Amazon Translate language: {language}"
        )

    return aws_code


def transcribe_language_code(language: str) -> str:
    """Resolve the source language without silently changing an explicit dialect."""
    code = language.strip().replace("_", "-").lower()

    if code in TRANSCRIBE_DEFAULT_LANGUAGE_CODES:
        return TRANSCRIBE_DEFAULT_LANGUAGE_CODES[code]

    if code in TRANSCRIBE_LANGUAGE_ALIASES:
        return TRANSCRIBE_LANGUAGE_ALIASES[code]

    supported_codes = (
        *TRANSCRIBE_DEFAULT_LANGUAGE_CODES.values(),
        *TRANSCRIBE_LANGUAGE_VARIANTS,
    )
    for language_code in supported_codes:
        if code == language_code.lower():
            return language_code

    raise ValueError(
        f"No Amazon Transcribe streaming language configured for {language!r}."
    )


@dataclass(frozen=True)
class TranscribeAudioInfo:
    """WAV properties needed to configure the stream and measure its duration."""

    sample_rate_hz: int
    original_channels: int
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.sample_rate_hz


def _read_transcribe_audio_info(audio: wave.Wave_read) -> TranscribeAudioInfo:
    if audio.getcomptype() != "NONE" or audio.getsampwidth() != 2:
        raise ValueError("Amazon Transcribe requires uncompressed PCM16 WAV input.")

    channels = audio.getnchannels()
    if channels not in (1, 2):
        raise ValueError(f"Expected mono or stereo WAV audio, got {channels} channels.")

    sample_rate_hz = audio.getframerate()
    if not (
        TRANSCRIBE_MIN_SAMPLE_RATE_HZ <= sample_rate_hz <= TRANSCRIBE_MAX_SAMPLE_RATE_HZ
    ):
        raise ValueError(
            f"Amazon Transcribe requires {TRANSCRIBE_MIN_SAMPLE_RATE_HZ:,} to "
            f"{TRANSCRIBE_MAX_SAMPLE_RATE_HZ:,} Hz, got {sample_rate_hz} Hz."
        )

    frame_count = audio.getnframes()
    if frame_count == 0:
        raise ValueError("The WAV file contains no audio frames.")

    return TranscribeAudioInfo(
        sample_rate_hz=sample_rate_hz,
        original_channels=channels,
        frame_count=frame_count,
    )


def _iter_transcribe_audio_chunks(
    audio: wave.Wave_read,
    info: TranscribeAudioInfo,
) -> Iterator[bytes]:
    """Yield mono PCM16 chunks, including a shorter final chunk if needed."""
    frames_per_chunk = round(info.sample_rate_hz * TRANSCRIBE_CHUNK_MS / 1000)
    bytes_per_frame = info.original_channels * audio.getsampwidth()
    frames_remaining = info.frame_count

    while frames_remaining:
        frames_to_read = min(frames_per_chunk, frames_remaining)
        raw_chunk = audio.readframes(frames_to_read)
        expected_bytes = frames_to_read * bytes_per_frame

        if len(raw_chunk) != expected_bytes:
            raise ValueError(
                f"Truncated WAV data: expected {expected_bytes} bytes in this chunk, "
                f"got {len(raw_chunk)}."
            )

        frames_remaining -= frames_to_read
        yield to_mono(raw_chunk, info.original_channels)


@contextmanager
def open_transcribe_audio(
    audio_path: Path,
) -> Iterator[tuple[TranscribeAudioInfo, Iterator[bytes]]]:
    """Keep the WAV file open while the caller consumes its audio chunks."""
    try:
        audio = wave.open(str(audio_path), "rb")
    except (wave.Error, EOFError) as error:
        raise ValueError(f"Cannot read WAV header in {audio_path.name}.") from error

    with audio:
        info = _read_transcribe_audio_info(audio)
        yield info, _iter_transcribe_audio_chunks(audio, info)


@dataclass
class AWSTranscribeStreamMetadata:
    """Audio properties and send times for one Transcribe session."""

    original_channels: int
    sample_rate: int
    audio_duration_seconds: float
    chunks_sent: int = 0
    audio_started_at_seconds: float | None = None
    audio_finished_at_seconds: float | None = None
    session_id: str | None = None


async def _wait_for_transcribe_cancel(cancel_event: Event) -> None:
    """Watch for cancellation even while the SDK is waiting for a response."""
    while not cancel_event.is_set():
        await asyncio.sleep(TRANSCRIBE_CANCEL_CHECK_SECONDS)


async def _cancel_transcribe_tasks(*tasks: asyncio.Task[None]) -> None:
    """Stop unfinished tasks and wait for their cleanup before returning."""
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


class AWSTranscribeProvider:
    """Stream WAV audio to Amazon Transcribe through the synchronous STT interface."""

    name = "amazon-transcribe"

    def __init__(self, *, region: str) -> None:
        self.region = region.strip()
        if not self.region:
            raise ValueError("Amazon Transcribe requires an AWS region.")
        self.metadata: AWSTranscribeStreamMetadata | None = None

    def stream(
        self,
        audio_path: Path,
        on_segment: Callable[[STTSegment], None],
        *,
        started_at: float,
        source_language: str,
        cancel_event: Event,
    ) -> None:
        self.metadata = None
        if cancel_event.is_set():
            return

        if sys.version_info < (3, 12):
            raise RuntimeError(
                "Amazon Transcribe streaming requires Python 3.12 or newer."
            )

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Run AWSTranscribeProvider.stream() outside an active asyncio event loop."
            )

        language_code = transcribe_language_code(source_language)
        with open_transcribe_audio(Path(audio_path)) as (info, chunks):
            metadata = AWSTranscribeStreamMetadata(
                original_channels=info.original_channels,
                sample_rate=info.sample_rate_hz,
                audio_duration_seconds=info.duration_seconds,
            )
            self.metadata = metadata
            asyncio.run(
                self._run_stream(
                    chunks=chunks,
                    metadata=metadata,
                    language_code=language_code,
                    started_at=started_at,
                    on_segment=on_segment,
                    cancel_event=cancel_event,
                )
            )

    async def _run_stream(
        self,
        *,
        chunks: Iterator[bytes],
        metadata: AWSTranscribeStreamMetadata,
        language_code: str,
        started_at: float,
        on_segment: Callable[[STTSegment], None],
        cancel_event: Event,
    ) -> None:
        """Wait for the stream to finish, the cascade to cancel, or the timeout to expire."""
        if cancel_event.is_set():
            return

        stream_task = asyncio.create_task(
            self._exchange_audio_and_transcripts(
                chunks=chunks,
                metadata=metadata,
                language_code=language_code,
                started_at=started_at,
                on_segment=on_segment,
                cancel_event=cancel_event,
            )
        )
        cancel_task = asyncio.create_task(_wait_for_transcribe_cancel(cancel_event))
        timeout = metadata.audio_duration_seconds + TRANSCRIBE_TIMEOUT_MARGIN_SECONDS

        try:
            done, _ = await asyncio.wait(
                {stream_task, cancel_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if stream_task in done:
                # Propagate errors from the stream instead of reporting success.
                await stream_task
            elif not done:
                raise TimeoutError(
                    f"Amazon Transcribe did not finish within {timeout:g} seconds."
                )
        finally:
            await _cancel_transcribe_tasks(stream_task, cancel_task)

    async def _exchange_audio_and_transcripts(
        self,
        *,
        chunks: Iterator[bytes],
        metadata: AWSTranscribeStreamMetadata,
        language_code: str,
        started_at: float,
        on_segment: Callable[[STTSegment], None],
        cancel_event: Event,
    ) -> None:
        """Send audio and receive transcripts concurrently over one AWS stream."""
        try:
            from aws_sdk_transcribe_streaming import (
                AsyncTranscribeStreamingClient,
                AsyncTranscribeStreamingConfig,
            )
            from aws_sdk_transcribe_streaming.models import (
                AudioEvent,
                AudioStreamAudioEvent,
                MediaEncoding,
                TranscriptResultStreamTranscriptEvent,
            )
            from smithy_http.aio.crt import AWSCRTHTTPClient
        except ImportError as error:
            raise RuntimeError(
                "Amazon Transcribe streaming dependencies are missing. "
                "Run uv sync --python 3.12 --extra aws."
            ) from error

        config = await AsyncTranscribeStreamingConfig.resolve(
            region=self.region,
            transport=AWSCRTHTTPClient(),
            max_attempts=1,
        )
        async with AsyncTranscribeStreamingClient(config=config) as client:
            stream = await client.start_stream_transcription(
                language_code=language_code,
                media_sample_rate_hertz=metadata.sample_rate,
                media_encoding=MediaEncoding.PCM,
            )

            async with stream:

                async def send_audio() -> None:
                    send_started = time.perf_counter()
                    metadata.audio_started_at_seconds = send_started - started_at
                    samples_ready = 0

                    try:
                        for chunk in chunks:
                            if cancel_event.is_set():
                                return

                            # Each mono PCM16 sample occupies two bytes.
                            samples_ready += len(chunk) // 2

                            # Match the send time to the end of this audio chunk.
                            deadline = (
                                send_started + samples_ready / metadata.sample_rate
                            )
                            await asyncio.sleep(
                                max(0.0, deadline - time.perf_counter())
                            )

                            if cancel_event.is_set():
                                return

                            await stream.input_stream.send(
                                AudioStreamAudioEvent(
                                    value=AudioEvent(audio_chunk=chunk)
                                )
                            )
                            metadata.chunks_sent += 1

                        metadata.audio_finished_at_seconds = (
                            time.perf_counter() - started_at
                        )
                    finally:
                        await stream.input_stream.close()

                async def receive_transcripts() -> None:
                    response, output = await stream.await_output()
                    if output is None:
                        raise RuntimeError(
                            "Amazon Transcribe returned no transcript stream."
                        )

                    metadata.session_id = response.session_id
                    final_result_ids: set[str] = set()
                    next_segment_id = 1

                    async for event in output:
                        received_at = time.perf_counter() - started_at
                        if not isinstance(event, TranscriptResultStreamTranscriptEvent):
                            raise RuntimeError(
                                f"Unexpected Amazon Transcribe event: {type(event).__name__}."
                            )

                        transcript = event.value.transcript
                        if transcript is None:
                            continue

                        for result in transcript.results or []:
                            if cancel_event.is_set():
                                return

                            if (
                                not result.alternatives
                                or result.result_id in final_result_ids
                            ):
                                continue

                            text = (result.alternatives[0].transcript or "").strip()
                            if not text:
                                continue

                            start = result.start_time
                            end = result.end_time
                            duration = (
                                end - start
                                if start is not None
                                and end is not None
                                and end >= start
                                else None
                            )
                            is_final = result.is_partial is False

                            on_segment(
                                STTSegment(
                                    segment_id=next_segment_id,
                                    text=text,
                                    is_final=is_final,
                                    start_seconds=start,
                                    duration_seconds=duration,
                                    received_at_seconds=received_at,
                                )
                            )

                            if is_final:
                                if result.result_id:
                                    final_result_ids.add(result.result_id)
                                next_segment_id += 1

                    if (
                        metadata.audio_finished_at_seconds is None
                        and not cancel_event.is_set()
                    ):
                        raise RuntimeError(
                            "Amazon Transcribe closed before all audio was sent."
                        )

                sender = asyncio.create_task(send_audio())
                receiver = asyncio.create_task(receive_transcripts())
                try:
                    await asyncio.gather(sender, receiver)
                finally:
                    await _cancel_transcribe_tasks(sender, receiver)


def create_aws_client(service: str, region: str):
    # create_aws_client("polly", region)
    # create an AWS client using the standard credential provider chain

    try:
        import boto3
        from botocore.config import Config
    except ImportError as error:
        raise RuntimeError(
            "AWS SDK is missing. Run uv sync --python 3.12 --extra aws."
        ) from error

    return boto3.client(
        service,
        region_name=region,
        config=Config(
            connect_timeout=10,
            read_timeout=20,
            retries={
                "mode": "standard",
                "total_max_attempts": 1,
            },
        ),
    )


class AWSTranslationProvider:
    """Translate individual text segments using Amazon Translate."""

    name = "amazon-translate"

    def __init__(self, *, region: str) -> None:
        self._client = create_aws_client("translate", region)
        self.request_characters = 0

    def close(self) -> None:
        """Release the underlying AWS client."""

        if self._client is not None:
            client, self._client = self._client, None
            client.close()

    def translate(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str,
    ) -> str:

        if self._client is None:
            raise RuntimeError("Amazon Translate client has already been closed.")

        if not text.strip():
            raise ValueError("Amazon Translate requires non-empty text.")

        source_code = translate_language_code(source_language)
        target_code = translate_language_code(target_language)

        if source_code == target_code:
            return text

        if len(text.encode("utf-8")) > MAX_TRANSLATE_TEXT_BYTES:
            raise ValueError(
                "Amazon Translate text exceeds the 10,000-byte request limit."
            )

        response = self._client.translate_text(
            Text=text,
            SourceLanguageCode=source_code,
            TargetLanguageCode=target_code,
        )

        self.request_characters += len(text)

        translated_text = response.get("TranslatedText")

        if not isinstance(translated_text, str) or not translated_text.strip():
            raise ValueError("Amazon Translate returned no usable translation.")

        return translated_text


@dataclass(frozen=True)
class PollyVoice:
    language_code: str
    voice_id: str
    engine: str


POLLY_VOICES = {
    "de": PollyVoice("de-DE", "Vicki", "neural"),
    "en": PollyVoice("en-US", "Joanna", "neural"),
    "fr": PollyVoice("fr-FR", "Lea", "neural"),
    "it": PollyVoice("it-IT", "Bianca", "neural"),
    "es": PollyVoice("es-ES", "Lucia", "neural"),
    "pl": PollyVoice("pl-PL", "Ola", "neural"),
    "ar": PollyVoice("arb", "Zeina", "standard"),
    "ru": PollyVoice("ru-RU", "Tatyana", "standard"),
    "tr": PollyVoice("tr-TR", "Burcu", "neural"),
    "en-gb": PollyVoice("en-GB", "Amy", "neural"),
    "en-au": PollyVoice("en-AU", "Olivia", "neural"),
    "de-ch": PollyVoice("de-CH", "Sabrina", "neural"),
    "fr-ca": PollyVoice("fr-CA", "Gabrielle", "neural"),
    "es-mx": PollyVoice("es-MX", "Mia", "neural"),
    "es-us": PollyVoice("es-US", "Lupe", "neural"),
    "ar-ae": PollyVoice("ar-AE", "Hala", "neural"),
}


def polly_voice_for_language(language: str) -> PollyVoice:
    """Resolve a configured Polly voice for a target language."""

    normalized_code = language.strip().replace("_", "-").lower()

    if normalized_code == "ar-xa":
        normalized_code = "ar"

    if normalized_code in POLLY_VOICES:
        return POLLY_VOICES[normalized_code]

    for voice in POLLY_VOICES.values():
        if voice.language_code.lower() == normalized_code:
            return voice

    raise ValueError(f"Unsupported or not configured Amazon Polly language: {language}")


class AWSPollyProvider:
    """Stream synthesized speech for individual translated segments."""

    name = "amazon-polly"
    audio_format = "wav"
    sample_rate = POLLY_SAMPLE_RATE

    def __init__(
        self,
        *,
        region: str,
        target_language: str,
    ) -> None:
        self.voice = polly_voice_for_language(target_language)
        self._client = create_aws_client("polly", region)

        self.request_characters: int | None = 0

    def close(self) -> None:
        """Release the underlying AWS client."""

        if self._client is not None:
            client, self._client = self._client, None
            client.close()

    def _record_character_usage(
        self,
        response: dict[str, object],
    ) -> None:
        """Collect reported usage without inventing missing billing data."""

        request_characters = response.get("RequestCharacters")

        if type(request_characters) is not int or request_characters < 0:
            self.request_characters = None
        elif self.request_characters is not None:
            self.request_characters += request_characters

    def synthesize_stream(
        self,
        text: str,
        *,
        on_chunk: Callable[[bytes], None],
    ) -> bytes:

        if self._client is None:
            raise RuntimeError("Amazon Polly client has already been closed.")

        if not text.strip():
            raise ValueError("Amazon Polly requires non-empty text.")

        if len(text) > MAX_POLLY_TEXT_CHARACTERS:
            raise ValueError(
                "Amazon Polly text exceeds the 3,000-character request limit."
            )

        response = self._client.synthesize_speech(
            Text=text,
            TextType="text",
            VoiceId=self.voice.voice_id,
            LanguageCode=self.voice.language_code,
            Engine=self.voice.engine,
            OutputFormat="pcm",
            SampleRate=str(self.sample_rate),
        )

        body = response.get("AudioStream")

        if body is None:
            raise ValueError("Amazon Polly returned no audio stream.")

        collected_pcm = bytearray()
        pending = b""

        try:
            if response.get("ContentType") != "audio/pcm":
                raise ValueError("Amazon Polly returned an unexpected audio encoding.")

            self._record_character_usage(response)

            for block in body.iter_chunks(chunk_size=POLLY_CHUNK_BYTES):
                if not block:
                    continue

                block = pending + block

                complete_length = len(block) - len(block) % 2

                pending = block[complete_length:]

                if complete_length:
                    pcm_chunk = block[:complete_length]

                    on_chunk(pcm_chunk)
                    collected_pcm.extend(pcm_chunk)

            if pending or not collected_pcm:
                raise ValueError("Amazon Polly returned empty or incomplete PCM audio.")

        finally:
            body.close()

        return pcm_to_wav(
            bytes(collected_pcm),
            self.sample_rate,
        )
