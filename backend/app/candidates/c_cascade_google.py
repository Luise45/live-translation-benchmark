# Google STT (chirp_3) -> Google Translate -> Google TTS.
# Documentation: https://aylinbuekuelmez.github.io/vier-live-translation-docs/phase-1-modellrecherche/google-cloud/

# Cost use is still None! Cost is not calculated yet

import math
import os
import time
import wave
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

# Uses the Function run streaming cascade provided in the repo
from app.benchmark.cascade_pipeline import run_cascade
from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.benchmark.glossary import Glossary, GlossarySupport
from app.candidates.c_deepgram_deepl_elevenlabs import (
    _load_env,
    env_float,
    is_audible,
    join_wav_segments,
)
from app.core.interfaces import Candidate
from app.core.models import (
    CandidateResult,
    STTSegment,
    SynthesizedSegment,
    TranslatedSegment,
)
from app.integrations.i_deepgram import normalize_language
from app.integrations.i_googleC_stt import MAX_PHRASES, GoogleStreamingSTTProvider
from app.integrations.i_googleC_translate import GoogleTranslationProvider
from app.integrations.i_googleC_tts import MODEL_ID as TTS_MODEL_ID
from app.integrations.i_googleC_tts import SAMPLE_RATE, GoogleTTSProvider
from app.integrations.i_openai import SILENCE_PEAK


# converts seconds to milliseconds
def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1000.0


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


class CascadeCandidate(Candidate):
    # sequence of the google services used.
    name = "cascade_google"
    provider = "google+google+google"
    architecture = "cascade"
    # STT: speech adaptation with the source terms. Translation: a Cloud Translation
    # glossary that was created beforehand from the same glossary file (see README).
    glossary_support = GlossarySupport(stt=True, translation=True)

    def __init__(
        self,
        *,
        warm_up: bool = True,
        tts_timeout_seconds: float = 10.0,
        tts_speed: float | None = None,
        segment_pause_ms: float | None = None,
    ) -> None:
        # Load configuration before initializing candidate-specific options.
        _load_env()
        self.warm_up = warm_up
        self.tts_timeout_seconds = tts_timeout_seconds
        self.tts_speed = tts_speed
        # .env setting CASCADE_SEGMENT_PAUSE_MS, same as the Deepgram cascade.
        self.segment_pause_ms = (
            segment_pause_ms
            if segment_pause_ms is not None
            else env_float("CASCADE_SEGMENT_PAUSE_MS", 0.0)
        )
        if (
            not math.isfinite(self.segment_pause_ms)
            or not 0 <= self.segment_pause_ms <= 2000
        ):
            raise ValueError("Segment pause must be between 0 and 2000 ms.")
        self.price_config = load_price_config(self.name)
        self.glossary: Glossary | None = None
        self.glossary_id = (os.getenv("GOOGLE_TRANSLATE_GLOSSARY_ID") or "").strip()

    def set_glossary(self, glossary: Glossary) -> None:
        """Use the glossary for every following turn; check the Google limits first."""
        languages = {language for entry in glossary.entries for language in entry}
        for language in sorted(languages):
            count = len(glossary.terms_for(language))
            if count > MAX_PHRASES:
                raise ValueError(
                    f"Google STT accepts at most {MAX_PHRASES} phrases; "
                    f"the glossary has {count} for {language!r}."
                )
        # Without the ID the status would report translation terms as applied.
        has_translations = any(len(entry) > 1 for entry in glossary.entries)
        if has_translations and not self.glossary_id:
            raise ValueError(
                "The glossary contains translations, but GOOGLE_TRANSLATE_GLOSSARY_ID "
                "is not set. Create the Cloud Translation glossary first (see README)."
            )
        self.glossary = glossary

    # runs the whole benchmark for one audio file and returns a CandidateResult
    def translate(
        self,
        audio_path: Path,
        source_language: str,
        target_language: str,
    ) -> CandidateResult:
        # fail early when the input path is mussing.
        # So when there is no audio.
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        source_code = normalize_language(source_language)
        target_code = normalize_language(target_language)
        # Glossary terms for this turn's direction (base codes, e.g. "de" for "de-DE").
        source_base, target_base = source_code.split("-")[0], target_code.split("-")[0]
        terms = self.glossary.terms_for(source_base) if self.glossary else []
        pairs = (
            self.glossary.pairs_for(source_base, target_base) if self.glossary else []
        )
        # The Google glossary is only used when the file has entries for this direction.
        glossary_id = self.glossary_id if pairs else None

        # Collect transcripts and timing data
        stt_segments: list[STTSegment] = []
        audio_segments: list[bytes] = []
        skipped_segments: list[dict[str, object]] = []
        first_chunk_at: float | None = None
        first_audible_chunk_at: float | None = None
        last_audible_chunk_at: float | None = None
        first_segment_at: float | None = None
        last_audio_at: float | None = None
        playback_end = 0.0
        tts_characters = 0
        tts_audio_seconds = 0.0
        started_at = 0.0

        def receive_chunk(segment: TranslatedSegment, chunk: bytes) -> None:
            # Runs for every TTS audio chunk. Records the first chunk and
            # the first and last audible chunk (seconds since started_at).
            nonlocal first_chunk_at, first_audible_chunk_at, last_audible_chunk_at
            received_at = time.perf_counter() - started_at
            if first_chunk_at is None:
                first_chunk_at = received_at  # any chunk, even silence
            if is_audible(chunk):  # silence does not count
                if first_audible_chunk_at is None:
                    first_audible_chunk_at = received_at  # set only once
                last_audible_chunk_at = received_at  # updated on every audible chunk

        # runs for every completed synthesized segment. It records the first and last arrival times and stores the audio.
        def receive_audio(segment: SynthesizedSegment) -> None:
            nonlocal first_segment_at, last_audio_at, playback_end
            nonlocal tts_characters, tts_audio_seconds
            now = time.perf_counter() - started_at
            if first_segment_at is None:
                first_segment_at = now
            last_audio_at = now
            with wave.open(BytesIO(segment.audio), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            pause = self.segment_pause_ms / 1000.0 if audio_segments else 0.0
            playback_end = max(playback_end + pause, now) + duration
            audio_segments.append(segment.audio)
            tts_characters += len(segment.source.text)
            tts_audio_seconds += duration

        # Keep a record of source segments that the cascade could not process.
        def skip(segment: STTSegment, reason: str) -> None:
            skipped_segments.append(
                {"segment_id": segment.segment_id, "reason": reason}
            )

        preparation_started = time.perf_counter()
        # ExitStack closes all providers even if setup or translation raises an error.
        with ExitStack() as resources:
            # Create TTS first so unsupported languages fail before any API call.
            tts_provider = GoogleTTSProvider(
                target_language=target_code,
                timeout_seconds=self.tts_timeout_seconds,
                speaking_rate=self.tts_speed,
            )
            resources.callback(tts_provider.close)
            stt_provider = GoogleStreamingSTTProvider(phrases=terms)
            resources.callback(stt_provider.close)
            translation_provider = GoogleTranslationProvider(glossary_id=glossary_id)
            resources.callback(translation_provider.close)
            # Optionally warm up the translation before measuring time starts.
            if self.warm_up:
                # warm up for fair Latency measurement since it includes gRPC session start
                translation_provider.warm_up()
                # start the clock
            started_at = time.perf_counter()
            # runs and it returns the translated segments.
            translated_segments = run_cascade(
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
        # Retrieve session details needed for timing and results
        metadata = stt_provider.metadata
        if metadata is None:
            raise RuntimeError("Google STT did not provide session metadata.")
        input_start = metadata.audio_started_at_seconds

        # timestamp relative to when audio input began
        def since_input(seconds: float | None) -> float | None:
            if seconds is None or input_start is None:
                return None
            return seconds - input_start

        # Latencies, all relative to started_at (same clock as the STT segments).
        source_end = metadata.audio_finished_at_seconds
        turn_gap = _diff(first_audible_chunk_at, source_end)
        completion_lag = _diff(last_audio_at, source_end)
        tail_latency = _diff(playback_end, source_end) if audio_segments else None

        translated_audio = (
            join_wav_segments(audio_segments, self.segment_pause_ms)
            if audio_segments
            else None
        )
        output_duration_s = None
        if translated_audio is not None:
            with wave.open(BytesIO(translated_audio), "rb") as audio:
                output_duration_s = audio.getnframes() / audio.getframerate()
        source_transcript = " ".join(
            segment.text.strip()
            for segment in stt_segments
            if segment.is_final and segment.text.strip()
        )
        translated_transcript = " ".join(
            segment.text.strip()
            for segment in translated_segments
            if segment.text.strip()
        )
        # Usage per stage as billed by Google: audio sent to STT, characters sent to
        # translation and to TTS.
        usage = {
            "stt": {"audio_seconds": metadata.audio_duration_seconds},
            "mt": {
                "characters": sum(
                    len(segment.text)
                    for segment in stt_segments
                    if segment.is_final and segment.text.strip()
                )
            },
            "tts": {"characters": tts_characters, "audio_seconds": tts_audio_seconds},
        }
        costs = calculate_costs(usage, self.price_config) if self.price_config else None
        # Return everything
        return CandidateResult(
            provider=self.provider,
            architecture=self.architecture,
            source_language=source_code,
            target_language=target_code,
            source_transcript=source_transcript or None,
            translated_transcript=translated_transcript or None,
            translated_audio=translated_audio,
            time_to_first_audio_ms=_ms(since_input(first_audible_chunk_at)),
            # Zeitstempel in Sekunden, source_start = 0
            source_start=0.0,  # Beginn der Einspielung
            source_end=since_input(
                metadata.audio_finished_at_seconds
            ),  # Ende der Einspielung
            first_target_audio=since_input(
                first_audible_chunk_at
            ),  # erster hörbarer TTS-Chunk
            target_end=since_input(last_audible_chunk_at),  # letzter hörbarer TTS-Chunk
            total_processing_time_ms=(finished_at - started_at) * 1000.0,
            candidate=self.name,
            model=f"google-stt-{stt_provider.model} + google-translate-v3 + {TTS_MODEL_ID}",
            input_audio_duration_s=metadata.audio_duration_seconds,
            output_audio_duration_s=output_duration_s,
            output_sample_rate=SAMPLE_RATE if translated_audio is not None else None,
            cost_usd=total_usd(costs) if costs else None,
            metadata={
                "ttfa_basis": "input_send_start_to_first_non_silent_tts_chunk",
                "tts_streaming": tts_provider.supports_streaming,
                # as defined in openAI
                "silence_peak": SILENCE_PEAK,
                "time_to_first_chunk_ms": _ms(since_input(first_chunk_at)),
                "time_to_first_complete_segment_ms": _ms(since_input(first_segment_at)),
                "turn_gap_ms": _ms(turn_gap),
                # last collected audio - source_end
                "completion_lag_ms": _ms(completion_lag),
                "tail_latency_ms": _ms(tail_latency),
                "setup_ms": (started_at - preparation_started) * 1000.0,
                "total_including_setup_ms": (finished_at - preparation_started)
                * 1000.0,
                "warm_up_enabled": self.warm_up,
                "stt_model": stt_provider.model,
                "stt_location": stt_provider.location,
                "translate_location": translation_provider.location,
                "glossary_stt_terms": len(terms),
                "glossary_translation_terms": len(pairs),
                "translate_glossary_id": glossary_id,
                "tts_voice": tts_provider.voice,
                "tts_speaking_rate": self.tts_speed,
                "segment_pause_ms": self.segment_pause_ms,
                "requested_source_language": source_language,
                "requested_target_language": target_language,
                "synthesized_segments": len(audio_segments),
                "translated_segments": len(translated_segments),
                "skipped_segments": skipped_segments,
                "google_request_id": metadata.request_id,
                "stt_segmentation": metadata.segmentation,
                # Segments that came from Google's own is_final (new words left).
                "stt_final_segments": metadata.final_segments,
                # Segments we made final ourselves after a pause.
                "stt_promoted_segments": metadata.promoted_segments,
                # Google's final did not start with the words already sent.
                "stt_reconciliation_mismatches": metadata.reconciliation_mismatches,
                "stt_pause_ms": stt_provider.pause_ms,
                "stt_stable_ms": stt_provider.stable_ms,
                "stt_voice_rms": stt_provider.voice_rms,
                # Diagnostic: when did the first interim text arrive (ms after input start)?
                "stt_first_interim_ms": _ms(
                    since_input(
                        next(
                            (
                                s.received_at_seconds
                                for s in stt_segments
                                if not s.is_final
                            ),
                            None,
                        )
                    )
                ),
                # Diagnostic: one entry per final segment. end_audio_s is the audio
                # position where the segment ends, received_ms is when it arrived,
                # so received_ms/1000 - end_audio_s is the STT lag of that segment.
                "stt_final_timeline": [
                    {
                        "segment_id": s.segment_id,
                        "start_audio_s": s.start_seconds,
                        "end_audio_s": (
                            None
                            if s.duration_seconds is None
                            else s.start_seconds + s.duration_seconds
                        ),
                        "received_ms": _ms(since_input(s.received_at_seconds)),
                        "text": s.text,
                    }
                    for s in stt_segments
                    if s.is_final
                ],
                "usage": usage,
                "costs": costs,
            },
        )
