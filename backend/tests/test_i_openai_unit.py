"""Unit-Tests für i_openai.py

Ausführen:   pytest -v test_i_openai.py
"""
import base64
import json
import queue
import wave
from pathlib import Path

import pytest
import websocket

import i_openai

TEST_CHUNK_FRAMES = 480 
RATE = 24000
AUDIO_OUT = bytes(range(200)) * 2  

# Hilfsfunktionen 
def make_pcm(frames: int) -> bytes:
    return bytes((i * 7) % 256 for i in range(frames * 2))


def make_wav(path: Path, pcm: bytes, rate: int = RATE, channels: int = 1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return path


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def audio_delta(data: bytes = AUDIO_OUT, **extra) -> dict:
    return {"type": "session.output_audio.delta", "delta": b64(data), **extra}