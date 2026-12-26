# streaming STT (gRPC) not Websocket. Sends WAV audio at real-time pace (100 ms chunks)
# speech to text v2
# Source of stt Information: https://docs.cloud.google.com/speech-to-text/docs/overview?hl=de
# Documentation: https://aylinbuekuelmez.github.io/vier-live-translation-docs/phase-1-modellrecherche/google-cloud/
import bisect
import os
import queue
import re
import threading
import time
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech

from app.core.models import STTSegment
from app.core.pcm16_to_mono import to_mono
from app.integrations.i_google_common import (
    close_client,
    default_project,
    to_bcp47,
)

# time of the single audio chunk.
CHUNK_MS = 100
# additional time at the end of sending audio.
RECEIVE_TIMEOUT = 20
# response while the text does not change, so we cannot wait for responses).
POLL_SECONDS = 0.05
# the text end are tolerated before the pause must start.
END_TOLERANCE_CHUNKS = 2


# helper to convert to mono if needed.
# def to_mono(pcm_data: bytes, channels: int) -> bytes:
#    if channels == 1:
#        return pcm_data
#    if channels != 2 or len(pcm_data) % 4:
#        raise ValueError("Expected complete stereo PCM16 frames.")
#    samples = np.frombuffer(pcm_data, dtype="<i2").reshape(-1, 2).astype(np.int32)
#    mono = (samples[:, 0] + samples[:, 1]) // 2
#    return mono.astype("<i2").tobytes()


# turns the offset time delta in a float number of seconds.
def _seconds(offset) -> float | None:
    total = getattr(offset, "total_seconds", None)
    return float(total()) if total else None


# RMS loudness of a mono PCM16 chunk (same scale as GOOGLE_STT_VOICE_RMS).
def _rms(mono_pcm: bytes) -> float:
    samples = np.frombuffer(mono_pcm, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0


# lower-case word without punctuation, so "geht's?" and "Geht's" compare equal.
def _norm(word: str) -> str:
    return re.sub(r"\W", "", word).casefold()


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
    # "pause_promotion" or "google_final_only" (documented per run).
    segmentation: str = "google_final_only"
    # segments that came from Google's own is_final (with new words left).
    final_segments: int = 0
    # segments that we made final ourselves after a pause.
    promoted_segments: int = 0
    # Google's final did not start with the words we had already sent.
    reconciliation_mismatches: int = 0


# Tracks how much audio was sent and how long the speech has been quiet.
# Written by the sender thread, read by the receiving thread (plain floats, GIL-safe).
class AudioActivity:
    def __init__(self, voice_rms: float) -> None:
        self.voice_rms = voice_rms
        self.position = 0.0  # seconds of audio sent so far
        self.last_voice_end = 0.0  # audio position where the last loud chunk ended
        self.chunks: list[tuple[float, bool]] = []

    def add_chunk(self, mono_pcm: bytes, seconds: float) -> None:
        self.position += seconds
        loud = _rms(mono_pcm) >= self.voice_rms
        if loud:
            self.last_voice_end = self.position
        self.chunks.append((self.position, loud))

    # how much silence is at the end of the audio that was sent until now.
    def trailing_silence(self) -> float:
        return self.position - self.last_voice_end

    def silence_after(self, t: float) -> float:
        n = len(self.chunks)
        first = bisect.bisect_right(self.chunks, t, hi=n, key=lambda c: c[0])
        start = None
        for j in range(first, min(first + END_TOLERANCE_CHUNKS + 1, n)):
            if not self.chunks[j][1]:
                start = j
                break
        if start is None:
            return 0.0
        stop = start
        while stop < n and not self.chunks[stop][1]:
            stop += 1
        run_start = self.chunks[start - 1][0] if start > 0 else 0.0
        return self.chunks[stop - 1][0] - run_start


# Chirp 3 only sends one is_final at the end of a turn. To get smaller pieces
# (like Deepgram endpointing=300) a stable interim text is promoted to a final
# segment when (a) the sent audio had a pause and (b) the text did not change.
# Already sent words are removed from later interims and from Google's final.
class PauseSegmenter:
    def __init__(self, pause_ms: int, stable_ms: int) -> None:
        self.pause_seconds = pause_ms / 1000
        self.stable_seconds = stable_ms / 1000
        self.sent_words: list[str] = []  # normalised words already sent as final
        self.text = ""  # latest interim text of the running utterance
        self.text_changed_at = 0.0
        self.text_end: float | None = None
        self.promoted = 0
        self.mismatches = 0

    # text of the interim without the words that were already sent.
    def remainder(self, text: str) -> str:
        if not self.sent_words:
            return text
        return " ".join(text.split()[len(self.sent_words) :])

    # remember the newest interim and when its text last changed.
    def observe(self, text: str, now: float, end: float | None = None) -> None:
        if text != self.text:
            self.text = text
            self.text_changed_at = now
            self.text_end = end
        elif end:
            self.text_end = end

    # returns the new words to send as final, or None if no promotion yet.
    def poll(self, now: float, trailing_silence: float) -> str | None:
        remaining = self.remainder(self.text)
        if not remaining:
            return None
        if trailing_silence < self.pause_seconds:
            return None
        if now - self.text_changed_at < self.stable_seconds:
            return None
        self.sent_words = [_norm(w) for w in self.text.split()]
        self.promoted += 1
        return remaining

    # Google's own final: check it, remove sent words and start a new utterance.
    def finish(self, text: str) -> str:
        words = text.split()
        sent = len(self.sent_words)
        if sent and [_norm(w) for w in words[:sent]] != self.sent_words:
            self.mismatches += 1
        remaining = self.remainder(text)
        self.sent_words = []
        self.text = ""
        self.text_end = None
        return remaining


# Chirp 3 accepts at most 1,000 biasing phrases per request and ignores boost values.
MAX_PHRASES = 1000


def recognition_config(
    *,
    sample_rate: int,
    language_code: str,
    model: str,
    phrases: list[str] | None = None,
) -> cloud_speech.RecognitionConfig:
    """Recognition config for streaming PCM16 mono audio, with optional glossary phrases.

    The phrases are sent as an inline phrase set (speech adaptation), so no
    PhraseSet resource has to be created in the Google Cloud project.
    """
    config = cloud_speech.RecognitionConfig(
        explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
            encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=sample_rate,
            audio_channel_count=1,
        ),
        language_codes=[language_code],
        model=model,
    )
    if phrases:
        if len(phrases) > MAX_PHRASES:
            raise ValueError(
                f"Google STT accepts at most {MAX_PHRASES} phrases, got {len(phrases)}."
            )
        config.adaptation = cloud_speech.SpeechAdaptation(
            phrase_sets=[
                cloud_speech.SpeechAdaptation.AdaptationPhraseSet(
                    inline_phrase_set=cloud_speech.PhraseSet(
                        phrases=[
                            cloud_speech.PhraseSet.Phrase(value=phrase)
                            for phrase in phrases
                        ]
                    )
                )
            ]
        )
    return config


# It defines the GCloud project, Eu location, chrip 3 Model. Uses the global Endpoint or other region. Opens a gRPC stream.
class GoogleStreamingSTTProvider:
    def __init__(
        self,
        *,
        project: str | None = None,
        location: str | None = None,
        model: str | None = None,
        interim_results: bool = True,
        pause_ms: int | None = None,
        stable_ms: int | None = None,
        voice_rms: float | None = None,
        phrases: list[str] | None = None,
    ) -> None:

        self.project = project or default_project()
        self.location = location or os.getenv("GOOGLE_STT_LOCATION", "eu")
        self.model = model or os.getenv("GOOGLE_STT_MODEL", "chirp_3")
        self.interim_results = interim_results
        # pause rule: 0 = off, only Google's own finals are used.
        self.pause_ms = (
            pause_ms
            if pause_ms is not None
            else int(os.getenv("GOOGLE_STT_PAUSE_MS", "300"))
        )
        self.stable_ms = (
            stable_ms
            if stable_ms is not None
            else int(os.getenv("GOOGLE_STT_STABLE_MS", "300"))
        )
        self.voice_rms = (
            voice_rms
            if voice_rms is not None
            else float(os.getenv("GOOGLE_STT_VOICE_RMS", "300"))
        )

        # Glossary terms of the source language for speech adaptation.
        self.phrases = [phrase.strip() for phrase in phrases or [] if phrase.strip()]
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

        # pause promotion needs interim results, otherwise there is nothing to promote.
        use_pause = self.pause_ms > 0 and self.interim_results
        segmenter = PauseSegmenter(self.pause_ms, self.stable_ms) if use_pause else None
        activity = AudioActivity(self.voice_rms)
        metadata.segmentation = "pause_promotion" if use_pause else "google_final_only"

        # configure streaming request like Deepgram, but with Google STT v2
        config = recognition_config(
            sample_rate=sample_rate,
            language_code=language_code,
            model=self.model,
            phrases=self.phrases,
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
                    chunk_frames = len(raw_chunk) // (channels * sample_width)
                    frames_sent += chunk_frames
                    deadline = send_started + frames_sent / sample_rate
                    delay = max(0.0, deadline - time.perf_counter())
                    if stop.wait(delay) or cancel_event.is_set():
                        return
                    mono_chunk = to_mono(raw_chunk, channels)
                    # remember loudness so the receiver knows about pauses.
                    activity.add_chunk(mono_chunk, chunk_frames / sample_rate)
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
        # A reader thread moves the responses into a queue. The main loop can then
        # also wake up without a response and check the pause rule by time.
        done = object()
        inbox: queue.Queue = queue.Queue()

        def read_responses() -> None:
            try:
                for response in responses:
                    inbox.put(response)
            except Exception as exc:  # re-raised in the main loop below
                inbox.put(exc)
            finally:
                inbox.put(done)

        threading.Thread(target=read_responses, daemon=True).start()

        next_segment_id = 1
        previous_end = 0.0
        # end offset of the newest interim; used as the end of a promoted segment.
        latest_end = 0.0

        # builds one STTSegment and gives it to the caller.
        def emit(text: str, *, is_final: bool, end: float | None) -> None:
            nonlocal previous_end
            has_end = end is not None and end > previous_end
            on_segment(
                STTSegment(
                    segment_id=next_segment_id,
                    text=text,
                    is_final=is_final,
                    start_seconds=previous_end,
                    duration_seconds=(end - previous_end) if has_end else None,
                    received_at_seconds=time.perf_counter() - started_at,
                    # there is no separate speech_final in Google STT v2; final segments are marked with is_final is true
                    speech_final=is_final,
                )
            )
            if is_final and has_end:
                previous_end = end

        try:
            while not cancel_event.is_set():
                try:
                    item = inbox.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    item = None
                if item is done:
                    break
                if isinstance(item, BaseException):
                    raise item

                if item is not None:
                    response = item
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
                        if end is not None and end > latest_end:
                            latest_end = end

                        if segmenter is None:
                            visible = text
                        elif result.is_final:
                            # Google's final: drop the words we already sent.
                            visible = segmenter.finish(text)
                        else:
                            segmenter.observe(text, time.perf_counter(), end)
                            visible = segmenter.remainder(text)

                        # nothing new left (everything was already sent as final).
                        if not visible:
                            if result.is_final and end is not None:
                                previous_end = max(previous_end, end)
                            continue
                        emit(visible, is_final=bool(result.is_final), end=end)
                        if result.is_final:
                            metadata.final_segments += 1
                            next_segment_id += 1

                # pause rule by time: runs also when Google sends nothing new.
                if segmenter is not None:
                    pause = (
                        activity.silence_after(segmenter.text_end)
                        if segmenter.text_end
                        else activity.trailing_silence()
                    )
                    promoted_text = segmenter.poll(time.perf_counter(), pause)
                    if promoted_text:
                        emit(promoted_text, is_final=True, end=latest_end)
                        metadata.promoted_segments += 1
                        next_segment_id += 1

            if segmenter is not None:
                metadata.reconciliation_mismatches = segmenter.mismatches

        finally:
            # Stop the sender and end the gRPC call, also after errors or cancel.
            stop.set()
            cancel = getattr(responses, "cancel", None)
            if cancel:
                try:
                    cancel()
                except Exception:
                    pass
