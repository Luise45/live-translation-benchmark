"""
Unit tests for integrations/i_deepl_voice.py.

No internet and no API key needed: the REST call and the WebSocket are fakes.
The fake server sends the messages from DeepL's WebSocket protocol.

Run (in folder backend/):
    python -m pytest tests/test_i_deepl_voice_unit.py -v
"""

import base64
import importlib
import io
import json
import queue
import sys
import threading
import types
import urllib.error
import wave

import numpy as np
import pytest


class FakeTimeout(Exception):
    pass


class FakeClosed(Exception):
    pass


@pytest.fixture
def voice(monkeypatch):
    """Imports i_deepl_voice with a fake websocket module."""
    fake = types.ModuleType("websocket")
    fake.WebSocketTimeoutException = FakeTimeout
    fake.WebSocketConnectionClosedException = FakeClosed
    fake.create_connection = None  # set by the tests that need it
    monkeypatch.setitem(sys.modules, "websocket", fake)  # if websocket-client is missing
    module = importlib.import_module("app.integrations.i_deepl_voice")
    monkeypatch.setattr(module, "websocket", fake)
    return module


def test_chunk_is_100_ms(voice):
    assert voice.CHUNK_FRAMES == 1600  # 16000 samples/s * 0.1 s
    assert voice.SOURCE_CONTENT_TYPE == "audio/pcm;encoding=s16le;rate=16000"
    assert voice.TARGET_CONTENT_TYPE == "audio/pcm;encoding=s16le;rate=24000"


def test_elapsed_ms(voice):
    assert voice.elapsed_ms(2.5, 1.0) == 1500.0
    assert voice.elapsed_ms(None, 1.0) is None
    assert voice.elapsed_ms(2.0, None) is None