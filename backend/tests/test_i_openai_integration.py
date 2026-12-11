# Integration tests for OpenAI API integraton
# python3.14 -m pytest -v .\test_i_openai_integration.py


import base64
import json
import queue
import wave

import pytest
import websocket

from app.benchmark import runner
from app.integrations import i_openai

RATE = 24000
AUDIO_OUT = bytes(range(200)) * 2


# input waw
def make_wav(path, frames=960):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames * 2))
    return path


# server simulation
class FakeWS:
    def __init__(self, error=None):
        self.error = error
        self.q = queue.Queue()
        self.q.put(json.dumps({"type": "session.created"}))

    def _put(self, event):
        self.q.put(json.dumps(event))

    def send(self, message):
        kind = json.loads(message)["type"]
        if kind == "session.update":
            self._put(
                {"type": "error", "error": {"message": self.error}}
                if self.error
                else {"type": "session.updated"}
            )
            # The server sends the transcript and audio in chunks, but here just send it all at once for simplicity.
        elif kind == "session.close":
            self._put({"type": "session.input_transcript.delta", "delta": "Hallo"})
            self._put({"type": "session.output_transcript.delta", "delta": "Hello"})
            self._put(
                {
                    "type": "session.output_audio.delta",
                    "delta": base64.b64encode(AUDIO_OUT).decode(),
                }
            )
            self._put({"type": "session.closed"})

    def recv(self):
        try:
            return self.q.get(timeout=2)
        except queue.Empty:
            raise websocket.WebSocketTimeoutException("timed out")

    def abort(self):
        pass

    def close(self):
        pass


# Run the real runner with the OpenAI candidate and a mocked WebSocket.
@pytest.fixture
def run_chain(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(i_openai, "CHUNK_FRAMES", 480)

    def _run(n_cases=1, repetitions=1, fakes=None):
        # One FakeWS per translate() call, in call order.
        fakes = iter(fakes or [FakeWS() for _ in range(n_cases * repetitions)])
        monkeypatch.setattr(
            i_openai.websocket, "create_connection", lambda url, **kw: next(fakes)
        )
        cases = [
            runner.BenchmarkCase(
                id=f"case{i}",
                audio_path=make_wav(tmp_path / f"case{i}.wav"),
                source_language="de-DE",
                target_language="en",
            )
            for i in range(n_cases)
        ]
        records = runner.run_benchmark(
            runner.BenchmarkConfig(
                candidates=["openai_s2s"],
                cases=cases,
                repetitions=repetitions,
                output_dir=tmp_path / "results",
            )
        )

        run_dir = next((tmp_path / "results").iterdir())
        # Read the JSONL results file, one line per case.
        lines = [
            json.loads(line)
            for line in (run_dir / "results.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        return records, run_dir, lines

    return _run


# A test case runs through. It checks the transkripts, that the costs are normal and that the audio is stored in the output directory.
def test_single_case_end_to_end(run_chain):
    records, run_dir, lines = run_chain()

    # Result converted into the common format (language codes normalized: de-DE -> de).
    rec = records[0]
    assert rec.error is None
    assert (rec.result.source_transcript, rec.result.translated_transcript) == (
        "Hallo",
        "Hello",
    )
    assert (rec.result.source_language, rec.result.target_language) == ("de", "en")
    assert rec.result.cost_usd > 0

    # Translated audio stored as WAV in audio/, containing the server's audio.
    with wave.open(str(run_dir / rec.audio_file), "rb") as w:
        assert w.readframes(w.getnframes()) == AUDIO_OUT

    # One JSONL line; raw audio bytes are not duplicated in the JSON.
    assert len(lines) == 1
    assert lines[0]["error"] is None
    assert lines[0]["result"]["translated_transcript"] == "Hello"
    assert "translated_audio" not in lines[0]["result"]


# Multiple cases and repetitions are all saved, in the order they were run
def test_multiple_cases_and_repetitions_are_all_saved(run_chain):
    records, run_dir, lines = run_chain(n_cases=2, repetitions=2)

    # 2 cases x 2 repetitions
    assert [(l["case_id"], l["repetition"]) for l in lines] == [
        ("case0", 1),
        ("case0", 2),
        ("case1", 1),
        ("case1", 2),
    ]
    assert len(records) == 4
    assert len(list((run_dir / "audio").glob("*.wav"))) == 4


# A provider error is recorded, but the run continues with the next case
def test_provider_error_is_recorded_and_run_continues(run_chain):
    # First call server rate-limits. Second call succeeds.
    fakes = [FakeWS(error="Rate limit reached"), FakeWS()]
    records, run_dir, lines = run_chain(n_cases=2, fakes=fakes)

    # The failed case is saved
    assert "OpenAI: Rate limit reached" in records[0].error
    assert records[0].result is None and records[0].audio_file is None
    assert records[1].error is None
    assert len(lines) == 2
    assert lines[0]["error"] and lines[1]["error"] is None
    assert len(list((run_dir / "audio").glob("*.wav"))) == 1
