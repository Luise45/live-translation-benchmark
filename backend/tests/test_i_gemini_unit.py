"""
Unit tests for integrations/i_gemini.py.

No internet and no API key needed: the websocket module is replaced by a fake.

Run (in folder backend/):
    uv run --locked python -m pytest tests/test_i_gemini_unit.py -v
"""

import base64
import importlib
import json
import queue
import sys
import threading
import types
import wave

import numpy as np
import pytest


class FakeTimeout(Exception):
    pass


class FakeClosed(Exception):
    pass


@pytest.fixture
def i_gemini(monkeypatch):
    """Imports i_gemini with a fake websocket module."""
    fake = types.ModuleType("websocket")
    fake.WebSocketTimeoutException = FakeTimeout
    fake.WebSocketConnectionClosedException = FakeClosed
    fake.create_connection = None  # set by the tests that need it
    monkeypatch.setitem(sys.modules, "websocket", fake)  # if websocket-client is missing
    module = importlib.import_module("app.integrations.i_gemini")
    monkeypatch.setattr(module, "websocket", fake)
    return module


def test_chunk_is_100_ms(i_gemini):
    assert i_gemini.CHUNK_FRAMES == 1600  # 16000 samples/s * 0.1 s

def test_elapsed_ms(i_gemini):
    assert i_gemini.elapsed_ms(2.5, 1.0) == 1500.0
    assert i_gemini.elapsed_ms(None, 1.0) is None
    assert i_gemini.elapsed_ms(2.0, None) is None