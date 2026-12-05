#  pytest -v test_i_openai.py

import base64
import json
import queue
import wave
import pytest
import websocket
import i_openai

RATE = 24000
AUDIO_OUT = bytes(range(200)) * 2

def b64(data):
    return base64.b64encode(data).decode()

def make_wav(path, frames=960):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames * 2))
    return path

class FakeWS:

    def __init__(self, after_update=None, after_close=None):
        self.q = queue.Queue()
        self.sent = []
        self.close_calls = 0
        self.after_update = after_update if after_update is not None else [{"type": "session.updated"}]
        self.after_close = after_close if after_close is not None else [
            {"type": "session.input_transcript.delta", "delta": "Hallo"},
            {"type": "session.output_transcript.delta", "delta": "Hello"},
            {"type": "session.output_audio.delta", "delta": b64(AUDIO_OUT)},
            {"type": "session.closed"},
        ]
        self.put({"type": "session.created"})

    def put(self, item):
        self.q.put(json.dumps(item) if isinstance(item, dict) else item)

    def send(self, message):
        data = json.loads(message)
        self.sent.append(data)
        if data["type"] == "session.update":
            [self.put(i) for i in self.after_update]
        elif data["type"] == "session.close":
            [self.put(i) for i in self.after_close]
    def recv(self):
        try:
            item = self.q.get(timeout=2)
        except queue.Empty:
            raise websocket.WebSocketTimeoutException("timed out")
        if isinstance(item, Exception):
            raise item
        return item

    def abort(self):
        self.q.put(ConnectionError("aborted"))

    def close(self):
        self.close_calls += 1