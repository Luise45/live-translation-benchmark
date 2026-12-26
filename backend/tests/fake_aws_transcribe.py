"""simulate transcribe SDK without connecting to AWS"""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock


class TranscriptEvent:
    def __init__(self, *results):
        transcript = SimpleNamespace(results=results)
        self.value = SimpleNamespace(transcript=transcript)


def transcript_result(result_id, text, *, partial=False):
    return SimpleNamespace(
        result_id=result_id,
        alternatives=[SimpleNamespace(transcript=text)],
        is_partial=partial,
        start_time=0.0,
        end_time=0.1,
    )


class FakeStream:
    def __init__(self):
        self.input_stream = self
        self.chunks = []
        self.first_chunk = asyncio.Event()
        self.input_closed = asyncio.Event()
        self.exited = False
        self.client_closed = False
        self.request = None
        self.end_early = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.exited = True

    async def send(self, event):
        self.chunks.append(event.value.audio_chunk)
        self.first_chunk.set()

    async def close(self):
        self.input_closed.set()

    async def await_output(self):
        return SimpleNamespace(session_id="test-session"), self.transcripts()

    async def transcripts(self):
        if self.end_early:
            return

        await self.first_chunk.wait()
        yield TranscriptEvent(transcript_result("a", "Hel", partial=True))

        await self.input_closed.wait()
        # Repeat the first final result to test duplicate handling.
        yield TranscriptEvent(
            transcript_result("a", "Hello"),
            transcript_result("a", "Hello"),
            transcript_result("b", "world"),
        )


def install_fake_transcribe(monkeypatch) -> FakeStream:
    """Replace the AWS streaming SDK for one test and return its stream."""
    fake = FakeStream()

    class FakeClient:
        def __init__(self, *, config):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            fake.client_closed = True

        async def start_stream_transcription(self, **request):
            fake.request = request
            return fake

    sdk = SimpleNamespace(
        AsyncTranscribeStreamingClient=FakeClient,
        AsyncTranscribeStreamingConfig=SimpleNamespace(resolve=AsyncMock()),
    )
    models = SimpleNamespace(
        AudioEvent=SimpleNamespace,
        AudioStreamAudioEvent=SimpleNamespace,
        MediaEncoding=SimpleNamespace(PCM="pcm"),
        TranscriptResultStreamTranscriptEvent=TranscriptEvent,
    )
    monkeypatch.setitem(sys.modules, "aws_sdk_transcribe_streaming", sdk)
    monkeypatch.setitem(sys.modules, "aws_sdk_transcribe_streaming.models", models)
    monkeypatch.setitem(
        sys.modules, "smithy_http.aio.crt", SimpleNamespace(AWSCRTHTTPClient=object)
    )
    return fake
