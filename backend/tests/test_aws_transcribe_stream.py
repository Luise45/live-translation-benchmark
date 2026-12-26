"""transcribe stream without connecting to AWS"""

import asyncio
import sys
import time
from threading import Event

import pytest

from app.core.audio_polly import pcm_to_wav
from app.integrations import i_aws
from tests.fake_aws_transcribe import install_fake_transcribe

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="Transcribe streaming requires Python 3.12."
)


@pytest.fixture
def stream(monkeypatch):
    return install_fake_transcribe(monkeypatch)


@pytest.fixture
def run_stream(tmp_path):
    path = tmp_path / "input.wav"
    path.write_bytes(pcm_to_wav(b"\x01\x00" * 2400, 16000))
    provider = i_aws.AWSTranscribeProvider(region="test-region")

    def run(on_segment, *, cancel_event=None):
        provider.stream(
            path,
            on_segment,
            started_at=time.perf_counter(),
            source_language="en-GB",
            cancel_event=cancel_event or Event(),
        )
        return provider.metadata

    return run


def test_sends_audio_at_real_time_pace(stream, run_stream):
    metadata = run_stream(lambda segment: None)

    assert stream.request["language_code"] == "en-GB"
    assert stream.request["media_sample_rate_hertz"] == 16000
    assert stream.request["media_encoding"] == "pcm"
    assert [len(chunk) for chunk in stream.chunks] == [3200, 1600]
    assert metadata.chunks_sent == 2
    assert metadata.session_id == "test-session"
    elapsed = metadata.audio_finished_at_seconds - metadata.audio_started_at_seconds
    assert elapsed >= 0.145
    assert stream.input_closed.is_set()
    assert stream.exited and stream.client_closed


def test_keeps_partial_and_final_ids_and_ignores_duplicate_finals(stream, run_stream):
    segments = []
    run_stream(segments.append)

    assert [(s.segment_id, s.text, s.is_final) for s in segments] == [
        (1, "Hel", False),
        (1, "Hello", True),
        (2, "world", True),
    ]
    assert segments[1].duration_seconds == pytest.approx(0.1)
    assert segments[0].received_at_seconds <= segments[1].received_at_seconds


def test_receives_transcript_before_sending_second_chunk(
    stream, run_stream, monkeypatch
):
    received = asyncio.Event()
    send = stream.send

    async def wait_for_first_transcript(event):
        if stream.chunks:
            await asyncio.wait_for(received.wait(), timeout=1)
        await send(event)

    monkeypatch.setattr(stream, "send", wait_for_first_transcript)
    run_stream(lambda segment: received.set())

    assert received.is_set()
    assert len(stream.chunks) == 2


def test_cancel_before_start_opens_no_stream(stream, run_stream):
    cancel = Event()
    cancel.set()

    assert run_stream(lambda segment: None, cancel_event=cancel) is None
    assert stream.request is None


def test_cancel_during_stream_stops_sending(stream, run_stream):
    cancel = Event()
    metadata = run_stream(lambda segment: cancel.set(), cancel_event=cancel)

    assert len(stream.chunks) == 1
    assert metadata.audio_finished_at_seconds is None
    assert stream.input_closed.is_set()
    assert stream.exited and stream.client_closed


def test_timeout_closes_stream_waiting_for_response(stream, run_stream, monkeypatch):
    async def no_response():
        await asyncio.Event().wait()

    monkeypatch.setattr(stream, "await_output", no_response)
    monkeypatch.setattr(i_aws, "TRANSCRIBE_TIMEOUT_MARGIN_SECONDS", 0.05)

    with pytest.raises(TimeoutError, match="Amazon Transcribe did not finish"):
        run_stream(lambda segment: None)

    assert stream.input_closed.is_set()
    assert stream.exited and stream.client_closed


def test_unexpected_end_of_output_raises_error(stream, run_stream):
    stream.end_early = True

    with pytest.raises(RuntimeError, match="closed before all audio was sent"):
        run_stream(lambda segment: None)

    assert stream.exited and stream.client_closed


def test_send_error_reaches_caller_and_closes_stream(stream, run_stream, monkeypatch):
    async def fail_send(event):
        raise OSError("Connection lost")

    monkeypatch.setattr(stream, "send", fail_send)
    with pytest.raises(OSError, match="Connection lost"):
        run_stream(lambda segment: None)

    assert stream.input_closed.is_set()
    assert stream.exited and stream.client_closed
