"""Streaming cascade tests without external providers."""

from threading import Event

import pytest

from app.benchmark.streaming_cascade import (
    run_streaming_cascade,
)
from app.core.models import STTSegment


class FakeSTTProvider:
    name = "fake-stt"

    def __init__(self, segments):
        self.segments = segments

    def stream(self, audio_path, on_segment, *, started_at, source_language, cancel_event):
        for segment in self.segments:
            on_segment(segment)


class FakeTranslationProvider:
    def __init__(self, name="fake-translation", prefix="EN"):
        self.name = name
        self.prefix = prefix
        self.calls = []

    def translate(self, text, *, source_language, target_language):
        self.calls.append((text, source_language, target_language))
        return f"{self.prefix}: {text}"


def test_final_segments_keep_order_and_data():
    interim = STTSegment(
        segment_id=1,
        text="Guten",
        is_final=False,
    )
    first = STTSegment(
        segment_id=10,
        text="Guten Tag",
        is_final=True,
        start_seconds=0.0,
        duration_seconds=1.2,
        received_at_seconds=0.0,
        speech_final=True,
    )
    empty = STTSegment(
        segment_id=11,
        text="   ",
        is_final=True,
    )
    second = STTSegment(
        segment_id=20,
        text="Wie geht es dir?",
        is_final=True,
        start_seconds=1.2,
        duration_seconds=1.5,
    )
    translator = FakeTranslationProvider()

    results = run_streaming_cascade(
        "test.wav",
        stt_provider=FakeSTTProvider(
            [interim, first, empty, second]
        ),
        translation_provider=translator,
        source_language="DE",
        target_language="EN-US",
    )

    assert translator.calls == [
        ("Guten Tag", "DE", "EN-US"),
        ("Wie geht es dir?", "DE", "EN-US"),
    ]
    assert [result.source.segment_id for result in results] == [10, 20]
    assert results[0].source is first
    assert results[1].source is second
    assert [result.text for result in results] == [
        "EN: Guten Tag",
        "EN: Wie geht es dir?",
    ]

    for result in results:
        assert result.translation_seconds >= 0
        assert result.completed_at_seconds >= result.translation_seconds

    assert (
        results[1].completed_at_seconds
        >= results[0].completed_at_seconds
    )


def test_translation_runs_during_stt_stream():
    translation_started = Event()
    second_segment_received = Event()

    class StreamingSTT:
        name = "streaming-test"

        def stream(self, audio_path, on_segment, *, started_at, source_language, cancel_event):
            on_segment(
                STTSegment(
                    segment_id=1,
                    text="Hallo",
                    is_final=True,
                )
            )

            if not translation_started.wait(timeout=5):
                raise AssertionError(
                    "Translation does not start during the stream."
                )

            on_segment(
                STTSegment(
                    segment_id=2,
                    text="Welt",
                    is_final=True,
                )
            )
            second_segment_received.set()

    class WaitingTranslator:
        name = "waiting-test"

        def translate(self, text, *, source_language, target_language):
            translation_started.set()

            if not second_segment_received.wait(timeout=5):
                raise AssertionError(
                    "Translation blocks STT reception."
                )

            return f"EN: {text}"

    results = run_streaming_cascade(
        "test.wav",
        stt_provider=StreamingSTT(),
        translation_provider=WaitingTranslator(),
        source_language="DE",
        target_language="EN-US",
    )

    assert [result.source.segment_id for result in results] == [1, 2]


@pytest.mark.parametrize(
    ("provider_name", "prefix"),
    [
        ("provider-a", "A"),
        ("provider-b", "B"),
    ],
)
def test_translation_provider_is_interchangeable(provider_name, prefix):
    segment = STTSegment(
        segment_id=1,
        text="Hallo",
        is_final=True,
    )
    translator = FakeTranslationProvider(
        name=provider_name,
        prefix=prefix,
    )

    results = run_streaming_cascade(
        "test.wav",
        stt_provider=FakeSTTProvider([segment]),
        translation_provider=translator,
        source_language="DE",
        target_language="EN-US",
    )

    assert results[0].provider == provider_name
    assert results[0].text == f"{prefix}: Hallo"


def test_translation_error_is_propagated():
    original_error = ValueError("Testfehler")

    class FailingTranslator:
        name = "failing-test"

        def translate(self, text, *, source_language, target_language):
            raise original_error

    with pytest.raises(RuntimeError) as caught:
        run_streaming_cascade(
            "test.wav",
            stt_provider=FakeSTTProvider(
                [STTSegment(1, "Hallo", True)]
            ),
            translation_provider=FailingTranslator(),
            source_language="DE",
            target_language="EN-US",
        )

    assert caught.value.__cause__ is original_error
    assert caught.value.stage == "translation"
    assert caught.value.segment_id == 1
    assert "stage=translation segment_id=1 error_type=ValueError" in str(caught.value)
    assert "Testfehler" not in str(caught.value)


def test_stt_error_is_propagated():
    original_error = ValueError("STT-Testfehler")

    class FailingSTT:
        name = "failing-stt"

        def stream(self, audio_path, on_segment, *, started_at, source_language, cancel_event):
            raise original_error

    with pytest.raises(ValueError) as caught:
        run_streaming_cascade(
            "test.wav",
            stt_provider=FailingSTT(),
            translation_provider=FakeTranslationProvider(),
            source_language="DE",
            target_language="EN-US",
        )

    assert caught.value is original_error


def test_empty_stream_returns_no_translations():
    translator = FakeTranslationProvider()

    results = run_streaming_cascade(
        "test.wav",
        stt_provider=FakeSTTProvider([]),
        translation_provider=translator,
        source_language="DE",
        target_language="EN-US",
    )

    assert results == []
    assert translator.calls == []


def test_observer_also_receives_interim_segments():
    """All segments are reported, but only final ones are translated."""

    interim = STTSegment(
        segment_id=1,
        text="Guten",
        is_final=False,
    )
    final = STTSegment(
        segment_id=1,
        text="Guten Tag",
        is_final=True,
    )

    observed_segments = []
    translator = FakeTranslationProvider()

    results = run_streaming_cascade(
        "test.wav",
        stt_provider=FakeSTTProvider([interim, final]),
        translation_provider=translator,
        on_segment=observed_segments.append,
        source_language="DE",
        target_language="EN-US",
    )

    assert observed_segments == [interim, final]
    assert translator.calls == [
        ("Guten Tag", "DE", "EN-US"),
    ]
    assert len(results) == 1
    assert results[0].source is final


def test_cascade_uses_shared_time_base(monkeypatch):
    """STT and translation share the same start time."""

    from app.benchmark import streaming_cascade

    # A fixed clock makes the test independent of machine speed.
    monkeypatch.setattr(
        streaming_cascade.time,
        "perf_counter",
        lambda: 105.0,
    )

    received_start_values = []

    class RecordingSTT:
        name = "recording-stt"

        def stream(self, audio_path, on_segment, *, started_at, source_language, cancel_event):
            received_start_values.append(started_at)

            on_segment(
                STTSegment(
                    segment_id=7,
                    text="Hallo",
                    is_final=True,
                    received_at_seconds=(
                        streaming_cascade.time.perf_counter()
                        - started_at
                    ),
                )
            )

    results = run_streaming_cascade(
        "test.wav",
        stt_provider=RecordingSTT(),
        translation_provider=FakeTranslationProvider(),
        started_at=100.0,
        source_language="DE",
        target_language="EN-US",
    )

    assert received_start_values == [100.0]
    assert len(results) == 1

    result = results[0]
    assert result.source.segment_id == 7
    assert result.source.received_at_seconds == 5.0
    assert result.completed_at_seconds == 5.0
    assert result.translation_seconds == 0.0

@pytest.mark.parametrize(
    ("provider_name", "audio_format", "audio_data"),
    [
        ("tts-a", "mp3", b"audio-a"),
        ("tts-b", "wav", b"audio-b"),
    ],
)
def test_tts_provider_is_interchangeable(
    provider_name, audio_format, audio_data
):
    """TTS receives translations; audio stays mapped to its segments."""

    class FakeTTS:
        def __init__(self):
            self.name = provider_name
            self.audio_format = audio_format
            self.calls = []

        def synthesize(self, text):
            self.calls.append(text)
            return audio_data

    source_segments = [
        STTSegment(10, "Hallo", True),
        STTSegment(20, "Welt", True),
    ]
    tts = FakeTTS()
    audio_segments = []

    translations = run_streaming_cascade(
        "test.wav",
        stt_provider=FakeSTTProvider(source_segments),
        translation_provider=FakeTranslationProvider(),
        tts_provider=tts,
        on_audio=audio_segments.append,
        source_language="DE",
        target_language="EN-US",
    )

    assert tts.calls == ["EN: Hallo", "EN: Welt"]
    assert len(audio_segments) == 2

    assert [
        segment.source.source.segment_id
        for segment in audio_segments
    ] == [10, 20]

    for index, segment in enumerate(audio_segments):
        assert segment.source is translations[index]
        assert segment.source.source is source_segments[index]
        assert segment.audio == audio_data
        assert segment.audio_format == audio_format
        assert segment.provider == provider_name
        assert segment.synthesis_seconds >= 0
        assert (
            segment.completed_at_seconds
            >= segment.source.completed_at_seconds
        )


def test_tts_error_is_propagated():
    original_error = ValueError("TTS-Testfehler")

    class FailingTTS:
        name = "failing-tts"
        audio_format = "mp3"

        def synthesize(self, text):
            raise original_error

    with pytest.raises(RuntimeError) as caught:
        run_streaming_cascade(
            "test.wav",
            stt_provider=FakeSTTProvider(
                [STTSegment(1, "Hallo", True)]
            ),
            translation_provider=FakeTranslationProvider(),
            tts_provider=FailingTTS(),
            on_audio=lambda segment: None,
            source_language="DE",
            target_language="EN-US",
        )

    assert caught.value.__cause__ is original_error


def test_tts_does_not_block_and_audio_arrives_before_stream_end():
    second_translation_finished = Event()
    first_audio_received = Event()
    stream_finished = Event()

    audio_segments = []
    audio_before_stream_end = []

    class StreamingSTT:
        name = "streaming-stt"

        def stream(self, audio_path, on_segment, *, started_at, source_language, cancel_event):
            try:
                on_segment(STTSegment(1, "Hallo", True))
                on_segment(STTSegment(2, "Welt", True))

                if not first_audio_received.wait(timeout=5):
                    raise AssertionError(
                        "No audio output before the STT stream ended."
                    )
            finally:
                stream_finished.set()

    class Translator:
        name = "test-translator"

        def translate(self, text, *, source_language, target_language):
            if text == "Welt":
                second_translation_finished.set()

            return f"EN: {text}"

    class WaitingTTS:
        name = "waiting-tts"
        audio_format = "mp3"

        def synthesize(self, text):
            if text == "EN: Hallo":
                if not second_translation_finished.wait(timeout=5):
                    raise AssertionError(
                        "TTS blocks the next translation."
                    )

            return text.encode("utf-8")

    def receive_audio(segment):
        audio_before_stream_end.append(
            not stream_finished.is_set()
        )
        audio_segments.append(segment)
        first_audio_received.set()

    translations = run_streaming_cascade(
        "test.wav",
        stt_provider=StreamingSTT(),
        translation_provider=Translator(),
        tts_provider=WaitingTTS(),
        on_audio=receive_audio,
        source_language="DE",
        target_language="EN-US",
    )

    assert stream_finished.is_set()
    assert second_translation_finished.is_set()
    assert audio_before_stream_end[0] is True

    assert [segment.source.segment_id for segment in translations] == [
        1,
        2,
    ]
    assert [
        segment.source.source.segment_id
        for segment in audio_segments
    ] == [1, 2]
    assert [segment.audio for segment in audio_segments] == [
        b"EN: Hallo",
        b"EN: Welt",
    ]
def test_stt_failure_skips_queued_translation_and_followup_tts(monkeypatch):
    """An in-flight translation can finish, but no pending API call may follow."""
    from app.benchmark import streaming_cascade

    failed = Event()
    translating = Event()
    monkeypatch.setattr(streaming_cascade, "Event", lambda: failed)
    original_error = RuntimeError("simulated STT failure")
    calls = []

    class STT:
        name = "stt"

        def stream(self, audio_path, on_segment, *, started_at, source_language, cancel_event):
            on_segment(STTSegment(1, "first", True))
            assert translating.wait(2)
            on_segment(STTSegment(2, "queued", True))
            raise original_error

    class Translator:
        name = "translation"

        def translate(self, text, *, source_language, target_language):
            calls.append(text)
            translating.set()
            assert failed.wait(2), "STT failure must signal the worker"
            return "translated"

    class TTS:
        name = "tts"
        audio_format = "wav"

        def synthesize(self, text):
            pytest.fail("Do not start synthesis after an STT failure")

    with pytest.raises(RuntimeError) as caught:
        run_streaming_cascade(
            "input.wav", stt_provider=STT(), translation_provider=Translator(),
            source_language="DE", target_language="EN-US", tts_provider=TTS(),
            on_audio=lambda result: pytest.fail("Unexpected audio"),
        )
    assert caught.value is original_error
    assert calls == ["first"]


def test_queue_wait_is_separate_from_translation_time(monkeypatch):
    from app.benchmark import streaming_cascade

    now = [105.0]
    queued = Event()
    monkeypatch.setattr(streaming_cascade.time, "perf_counter", lambda: now[0])

    class STT:
        name = "stt"

        def stream(self, audio_path, on_segment, *, started_at, source_language, cancel_event):
            on_segment(STTSegment(1, "first", True))
            on_segment(STTSegment(2, "second", True))
            queued.set()

    class Translator:
        name = "translator"

        def translate(self, text, *, source_language, target_language):
            if text == "first":
                assert queued.wait(2)
                now[0] = 112.0
            return text

    results = run_streaming_cascade(
        "input.wav", stt_provider=STT(), translation_provider=Translator(),
        source_language="ES", target_language="DE", started_at=100.0,
    )
    assert results[1].queue_wait_seconds == 7.0
    assert results[1].translation_seconds == 0.0
    assert results[1].completed_at_seconds == 12.0


def test_tts_queue_wait_is_separate_from_synthesis_time(monkeypatch):
    """A busy TTS worker delays the next segment without delaying translation."""
    from app.benchmark import streaming_cascade

    now = [105.0]
    third_translation_started = Event()
    monkeypatch.setattr(streaming_cascade.time, "perf_counter", lambda: now[0])

    class Translator:
        name = "translator"

        def translate(self, text, *, source_language, target_language):
            if text == "third":
                # The second translation has already entered the TTS queue.
                third_translation_started.set()
            return text

    class TTS:
        name = "tts"
        audio_format = "mp3"

        def synthesize(self, text):
            if text == "first":
                assert third_translation_started.wait(2)
                now[0] = 112.0
            else:
                now[0] += 3.0
            return text.encode()

    audio = []
    translations = run_streaming_cascade(
        "input.wav",
        stt_provider=FakeSTTProvider([
            STTSegment(1, "first", True),
            STTSegment(2, "second", True),
            STTSegment(3, "third", True),
        ]),
        translation_provider=Translator(), tts_provider=TTS(),
        source_language="DE", target_language="EN-US",
        on_audio=audio.append, started_at=100.0,
    )
    assert [segment.source.source.segment_id for segment in audio] == [1, 2, 3]
    assert audio[1].source is translations[1]
    assert audio[1].queue_wait_seconds == 7.0
    assert audio[1].synthesis_seconds == 3.0
    assert audio[1].completed_at_seconds == 15.0


@pytest.mark.parametrize("worker_stage", ["translation", "tts"])
def test_concurrent_stt_and_worker_errors_are_logged(caplog, worker_stage):
    """Keep both failure records even when the STT exception is propagated."""
    worker_started = Event()
    cancellation = []
    stt_error = RuntimeError("private STT response")
    worker_error = ValueError("private provider credential")

    class STT:
        name = "stt"

        def stream(self, audio_path, on_segment, *, started_at,
                   source_language, cancel_event):
            cancellation.append(cancel_event)
            on_segment(STTSegment(42, "private transcript", True))
            assert worker_started.wait(2)
            raise stt_error

    def fail_in_flight():
        worker_started.set()
        assert cancellation[0].wait(2)
        raise worker_error

    class Translator:
        name = "translator"

        def translate(self, text, *, source_language, target_language):
            if worker_stage == "translation":
                fail_in_flight()
            return text

    class TTS:
        name = "tts"
        audio_format = "mp3"

        def synthesize(self, text):
            fail_in_flight()

    with caplog.at_level("ERROR", logger="app.benchmark.streaming_cascade"):
        with pytest.raises(RuntimeError) as caught:
            run_streaming_cascade(
                "input.wav", stt_provider=STT(), translation_provider=Translator(),
                tts_provider=TTS(), on_audio=lambda segment: None,
                source_language="DE", target_language="EN-US",
            )

    assert caught.value is stt_error
    records = [r for r in caplog.records if r.name == "app.benchmark.streaming_cascade"]
    assert len(records) == 2
    assert {(r.cascade_stage, r.segment_id, r.error_type) for r in records} == {
        ("stt", None, "RuntimeError"), (worker_stage, 42, "ValueError"),
    }
    assert all(r.exc_info is None for r in records)
    assert "private" not in caplog.text


def test_streamed_chunk_reaches_consumer_before_tts_completion():
    delivered = []
    complete = []
    class TTS:
        name = "streaming-fake"
        audio_format = "wav"
        def synthesize_stream(self, text, *, on_chunk):
            on_chunk(b"first")
            assert delivered == [(17, b"first")]
            assert not complete
            on_chunk(b"second")
            return b"complete-wav"
        def synthesize(self, text):
            raise AssertionError("Must use streaming capability")
    run_streaming_cascade(
        "unused.wav", stt_provider=FakeSTTProvider([STTSegment(17, "Hallo", True)]),
        translation_provider=FakeTranslationProvider(), tts_provider=TTS(),
        source_language="de", target_language="en",
        on_audio=complete.append,
        on_audio_chunk=lambda segment, chunk: delivered.append((segment.source.segment_id, chunk)),
    )
    assert delivered == [(17, b"first"), (17, b"second")]
    assert complete[0].audio == b"complete-wav"


def test_observer_failure_is_recorded_even_if_stt_ignores_callback_errors(caplog):
    def observer(segment):
        raise ValueError('private callback detail')
    with pytest.raises(RuntimeError):
        run_streaming_cascade(
            'unused.wav', stt_provider=FakeSTTProvider([STTSegment(1, 'Hello', True)]),
            translation_provider=FakeTranslationProvider(),
            source_language='en', target_language='de', on_segment=observer,
        )
    assert 'stage=on_segment' in caplog.text
    assert 'private callback detail' not in caplog.text


def test_chunk_callback_failure_stops_stream(caplog):
    class TTS:
        name = 'fake-stream'
        audio_format = 'wav'
        def synthesize_stream(self, text, *, on_chunk):
            on_chunk(b'first')
            pytest.fail('A failing consumer must stop reception')
    def consumer(segment, chunk):
        raise ValueError('private consumer detail')
    with pytest.raises(RuntimeError):
        run_streaming_cascade(
            'unused.wav', stt_provider=FakeSTTProvider([STTSegment(1, 'Hello', True)]),
            translation_provider=FakeTranslationProvider(), tts_provider=TTS(),
            source_language='en', target_language='de', on_audio=lambda item: None,
            on_audio_chunk=consumer,
        )
    assert 'private consumer detail' not in caplog.text


def test_empty_translation_is_skipped_and_reported_without_stopping_next_segment():
    class Translation(FakeTranslationProvider):
        def translate(self, text, **kwargs):
            return '' if text == 'filler' else 'Hello'
    skipped = []
    result = run_streaming_cascade(
        'unused.wav', stt_provider=FakeSTTProvider([STTSegment(1, 'filler', True), STTSegment(2, 'Hallo', True)]),
        translation_provider=Translation(), source_language='de', target_language='en',
        on_skipped_segment=lambda item, reason: skipped.append((item.segment_id, reason)),
    )
    assert skipped == [(1, 'empty_translation')]
    assert [item.source.segment_id for item in result] == [2]
