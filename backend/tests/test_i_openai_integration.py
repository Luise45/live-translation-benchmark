# Integration tests for OpenAI API integraton
# python3.14 -m pytest -v .\test_i_openai.py


import base64
import json
import queue
import wave

import pytest
import websocket

from app import runner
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
            self._put({"type": "error", "error": {"message": self.error}} if self.error
                      else {"type": "session.updated"})
        elif kind == "session.close": 
            self._put({"type": "session.input_transcript.delta", "delta": "Hallo"})
            self._put({"type": "session.output_transcript.delta", "delta": "Hello"})
            self._put({"type": "session.output_audio.delta",
                       "delta": base64.b64encode(AUDIO_OUT).decode()})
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

@pytest.fixture
def run_chain(monkeypatch, tmp_path):
    #Run the real runner with the OpenAI candidate and a mocked WebSocket.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(i_openai, "CHUNK_FRAMES", 480) 

    def _run(n_cases=1, repetitions=1, fakes=None):
        # One FakeWS per translate() call, in call order.
        fakes = iter(fakes or [FakeWS() for _ in range(n_cases * repetitions)])
        monkeypatch.setattr(i_openai.websocket, "create_connection",
                            lambda url, **kw: next(fakes))

        cases = [
            runner.BenchmarkCase(id=f"case{i}", audio_path=make_wav(tmp_path / f"case{i}.wav"),
                                 source_language="de-DE", target_language="en")
            for i in range(n_cases)
        ]
        records = runner.run_benchmark(runner.BenchmarkConfig(
            candidates=["openai_s2s"], cases=cases,
            repetitions=repetitions, output_dir=tmp_path / "results"))

        run_dir = next((tmp_path / "results").iterdir()) 
        lines = [json.loads(line) for line in
                 (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        return records, run_dir, lines
    return _run