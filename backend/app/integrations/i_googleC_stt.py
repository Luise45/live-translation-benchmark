# streaming STT (gRPC) not Websocket. Sends WAV audio at real-time pace (100 ms chunks)
# speech to text v2
# Source of stt Information: https://docs.cloud.google.com/speech-to-text/docs/overview?hl=de
# Documentation: https://aylinbuekuelmez.github.io/vier-live-translation-docs/phase-1-modellrecherche/google-cloud/
import os
import threading
import time
import wave
from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech
import google.auth
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
import numpy as np


from app.core.models import STTSegment
from app.integrations.i_google_common import (
    close_client,
    default_project,
    normalize_language,
    to_bcp47,
)

# time of the single audio chunk.
CHUNK_MS = 100
# additional time at the end of sending audio.
RECEIVE_TIMEOUT = 20


# helper to convert to mono if needed.
def to_mono(pcm_data: bytes, channels: int) -> bytes:
    if channels == 1:
        return pcm_data
    if channels != 2 or len(pcm_data) % 4:
        raise ValueError("Expected complete stereo PCM16 frames.")
    samples = np.frombuffer(pcm_data, dtype="<i2").reshape(-1, 2).astype(np.int32)
    mono = (samples[:, 0] + samples[:, 1]) // 2
    return mono.astype("<i2").tobytes()


# turns the offset time delta in a float number of seconds.
def _seconds(offset) -> float | None:
    total = getattr(offset, "total_seconds", None)
    return float(total()) if total else None


# Data class for the run measurements including the metrics for latency.
@dataclass
class GoogleStreamMetadata:
    original_channels: int
    sample_rate: int
    audio_duration_seconds: float
    chunks_sent: int = 0
    audio_finished_at_seconds: float | None = None
    request_id: str | None = None
    audio_started_at_seconds: float | None = None


# It defines the GCloud project, Eu location, chrip 3 Model. Uses the global Endpoint or other region. Opens a gRPC stream.
class GoogleStreamingSTTProvider:
    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        interim_results: bool = True,
    ) -> None:

        self.project = project or default_project()
        self.location = location or os.getenv("GOOGLE_STT_LOCATION", "eu")
        self.model = model or os.getenv("GOOGLE_STT_MODEL", "chirp_3")
        self.interim_results = interim_results
        self.metadata: GoogleStreamMetadata | None = None
        # Non-global locations need the matching regional endpoint.
        endpoint = (
            "speech.googleapis.com"
            if self.location == "global"
            else f"{self.location}-speech.googleapis.com"
        )
        self.client = SpeechClient(client_options=ClientOptions(api_endpoint=endpoint))
        self.recognizer = (
            f"projects/{self.project}/locations/{self.location}/recognizers/_"
        )

    # closes client with help of google common
    def close(self) -> None:
        close_client(self.client)

    # streaming STT gRPC: send audio in chunks, receive segments in real-time.
    def stream(
        self,
        audio_path: Path,
        on_segment: Callable[[STTSegment], None],
        *,
        started_at: float,
        source_language: str,
        cancel_event: threading.Event,
    ) -> None:
        self.metadata = None
        language_code = to_bcp47(source_language)
        if cancel_event.is_set():
            return
        # check audio file
        path = Path(audio_path)
        with wave.open(str(path), "rb") as audio:
            channels = audio.getnchannels()
            sample_rate = audio.getframerate()
            sample_width = audio.getsampwidth()
            compression = audio.getcomptype()
            duration = audio.getnframes() / sample_rate
        # check audio format
        if compression != "NONE" or sample_width != 2:
            raise ValueError("Only uncompressed PCM16 WAV is supported.")
        if channels not in (1, 2):
            raise ValueError("The WAV file must be mono or stereo.")

        metadata = GoogleStreamMetadata(
            original_channels=channels,
            sample_rate=sample_rate,
            audio_duration_seconds=duration,
        )
        self.metadata = metadata

        # configure streaming request like Deepgram, but with Google STT v2
        config = cloud_speech.RecognitionConfig(
            explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
                encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate,
                audio_channel_count=1,
            ),
            language_codes=[language_code],
            model=self.model,
        )
        streaming_config = cloud_speech.StreamingRecognitionConfig(
            config=config,
            streaming_features=cloud_speech.StreamingRecognitionFeatures(
                interim_results=self.interim_results,
            ),
        )

        stop = threading.Event()

        # The sending side
        def requests() -> Iterator[cloud_speech.StreamingRecognizeRequest]:
            # give over config first then the Audio in real-time chunks
            yield cloud_speech.StreamingRecognizeRequest(
                recognizer=self.recognizer, streaming_config=streaming_config
            )
            with wave.open(str(path), "rb") as audio:
                # paces the chunks in real time
                frames_per_chunk = max(1, round(sample_rate * CHUNK_MS / 1000))
                frames_sent = 0
                send_started = time.perf_counter()
                metadata.audio_started_at_seconds = send_started - started_at
                # send audio in chunks, wait for the right time to send each chunk
                while not stop.is_set() and not cancel_event.is_set():
                    raw_chunk = audio.readframes(frames_per_chunk)
                    if not raw_chunk:
                        break
                    frames_sent += len(raw_chunk) // (channels * sample_width)
                    deadline = send_started + frames_sent / sample_rate
                    delay = max(0.0, deadline - time.perf_counter())
                    if stop.wait(delay) or cancel_event.is_set():
                        return
                    yield cloud_speech.StreamingRecognizeRequest(
                        audio=to_mono(raw_chunk, channels)
                    )
                    metadata.chunks_sent += 1

            if not stop.is_set() and not cancel_event.is_set():
                # source_end for the latency metrics (turn gap, completion lag).
                metadata.audio_finished_at_seconds = time.perf_counter() - started_at
                # Start the call with the plus 20s

        responses = self.client.streaming_recognize(
            requests=requests(), timeout=duration + RECEIVE_TIMEOUT
        )

        next_segment_id = 1
        previous_end = 0.0
        try:
            for response in responses:
                if cancel_event.is_set():
                    break
                request_id = getattr(response.metadata, "request_id", "")
                if request_id and metadata.request_id is None:
                    metadata.request_id = request_id
                # process each result in the response, create STTSegment objects, and call on_segment callback
                for result in response.results:
                    if not result.alternatives:
                        continue
                    text = result.alternatives[0].transcript.strip()
                    if not text:
                        continue
                    # An unset offset arrives as 0, so only a later end counts.
                    end = _seconds(result.result_end_offset)
                    has_end = end is not None and end > previous_end
                    # build the Segement with duration, arrival time, text
                    segment = STTSegment(
                        segment_id=next_segment_id,
                        text=text,
                        is_final=bool(result.is_final),
                        start_seconds=previous_end,
                        duration_seconds=(end - previous_end) if has_end else None,
                        received_at_seconds=time.perf_counter() - started_at,
                        # there is no separate speech_final in Google STT v2; final segments are marked with is_final is true
                        speech_final=bool(result.is_final),
                    )
                    on_segment(segment)

                    if result.is_final:
                        next_segment_id += 1
                        if has_end:
                            previous_end = end
        finally:
            # Stop the sender and end the gRPC call, also after errors or cancel.
            stop.set()
            cancel = getattr(responses, "cancel", None)
            if cancel:
                try:
                    cancel()
                except Exception:
                    pass
