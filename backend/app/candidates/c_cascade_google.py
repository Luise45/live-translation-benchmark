# Google STT (chirp_3) -> Google Translate -> Google TTS.

from array import array
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
import time
import wave

from dotenv import load_dotenv

from app.benchmark.streaming_cascade import run_streaming_cascade
from app.core.interfaces import Candidate
from app.core.models import CandidateResult, STTSegment, SynthesizedSegment, TranslatedSegment
from app.integrations.i_google_common import normalize_language
from app.integrations.i_googleC_stt import GoogleStreamingSTTProvider
from app.integrations.i_googleC_translate import GoogleTranslationProvider
from app.integrations.i_googleC_tts import MODEL_ID as TTS_MODEL_ID
from app.integrations.i_googleC_tts import SAMPLE_RATE, GoogleTTSProvider
from app.integrations.i_openai import SILENCE_PEAK

def join_wav_segments(segments: list[bytes]) -> bytes:
      # At least one WAV segment is needed to build an output file.
    if not segments:
        raise ValueError("Expected at least one audio segment.")
    frames = []
    for index, data in enumerate(segments, start=1):
         # Open each in-memory WAV so its format and raw audio frames can be checked.
        with wave.open(BytesIO(data), "rb") as audio:
            params = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
            if params != (1, 2, SAMPLE_RATE):
                raise ValueError(f"Segment {index} is not mono PCM16 at {SAMPLE_RATE} Hz: {params}.")
            frames.append(audio.readframes(audio.getnframes()))
    buffer = BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(b"".join(frames))
    return buffer.getvalue()

def _load_env() -> None:
    #Load the .env file. Authentication through shell is also okay
    here = Path(__file__).resolve()
    for directory in (here.parent, *here.parents):
        if (directory / ".env").is_file():
            load_dotenv(directory / ".env", override=False)
            return


def is_audible(pcm: bytes) -> bool:
    #Return True if a PCM16 chunk peaks at or above SILENCE_PEAK. ( defined in openAI)
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % 2])
     # a simple check for non-silent audio. Just based on observation form openAI logs.
    return bool(samples) and max(abs(sample) for sample in samples) >= SILENCE_PEAK

def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1000.0


class CascadeCandidate(Candidate):
    # sequence of the google services used.
    name = "cascade_google"
    provider = "google+google+google"
    architecture = "cascade"

    def __init__(self, *, warm_up: bool = False, tts_timeout_seconds: float = 10.0,
                 tts_speed: float | None = None) -> None:
          # Load configuration before initializing candidate-specific options.
        _load_env()
        self.warm_up = warm_up
        self.tts_timeout_seconds = tts_timeout_seconds
        self.tts_speed = tts_speed

    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        source_code = normalize_language(source_language)
        target_code = normalize_language(target_language)

        stt_segments: list[STTSegment] = []
        audio_segments: list[bytes] = []
        skipped_segments: list[dict[str, object]] = []
        first_chunk_at: float | None = None
        first_audible_chunk_at: float | None = None
        first_segment_at: float | None = None
        started_at = 0.0

        def receive_chunk(segment: TranslatedSegment, chunk: bytes) -> None:
            nonlocal first_chunk_at, first_audible_chunk_at
            received_at = time.perf_counter() - started_at
            if first_chunk_at is None:
                first_chunk_at = received_at
            if first_audible_chunk_at is None and is_audible(chunk):
                first_audible_chunk_at = received_at

        def receive_audio(segment: SynthesizedSegment) -> None:
            nonlocal first_segment_at
            if first_segment_at is None:
                first_segment_at = time.perf_counter() - started_at
            audio_segments.append(segment.audio)

        def skip(segment: STTSegment, reason: str) -> None:
            skipped_segments.append({"segment_id": segment.segment_id, "reason": reason})

        preparation_started = time.perf_counter()
        with ExitStack() as resources:
            # Create TTS first so unsupported languages fail before any API call.
            tts_provider = GoogleTTSProvider(
                target_language=target_code,
                timeout_seconds=self.tts_timeout_seconds,
                speaking_rate=self.tts_speed,
            )
            resources.callback(tts_provider.close)
            stt_provider = GoogleStreamingSTTProvider()
            resources.callback(stt_provider.close)
            translation_provider = GoogleTranslationProvider()
            resources.callback(translation_provider.close)
            if self.warm_up:
                translation_provider.warm_up()
            started_at = time.perf_counter()
            translated_segments = run_streaming_cascade(
                audio_path,
                stt_provider=stt_provider,
                translation_provider=translation_provider,
                source_language=source_code,
                target_language=target_code,
                tts_provider=tts_provider,
                on_audio=receive_audio,
                on_audio_chunk=receive_chunk,
                on_segment=stt_segments.append,
                on_skipped_segment=skip,
                started_at=started_at,
            )
        finished_at = time.perf_counter()

        metadata = stt_provider.metadata
        if metadata is None:
            raise RuntimeError("Google STT did not provide session metadata.")
        input_start = metadata.audio_started_at_seconds

        def since_input(seconds: float | None) -> float | None:
            if seconds is None or input_start is None:
                return None
            return seconds - input_start

        translated_audio = join_wav_segments(audio_segments) if audio_segments else None
        output_duration_s = None
        if translated_audio is not None:
            with wave.open(BytesIO(translated_audio), "rb") as audio:
                output_duration_s = audio.getnframes() / audio.getframerate()
        source_transcript = " ".join(
            segment.text.strip() for segment in stt_segments if segment.is_final and segment.text.strip()
        )
        translated_transcript = " ".join(
            segment.text.strip() for segment in translated_segments if segment.text.strip()
        )

        )