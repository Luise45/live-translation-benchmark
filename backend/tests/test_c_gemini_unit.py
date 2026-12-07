"""
Unit tests for candidates/c_gemini.py.

i_gemini.translate() is replaced by a fake, so no API key is needed.
(The integration itself is tested in tests/test_i_gemini_unit.py.)

Run (in folder backend/):
    uv run --locked python -m pytest tests/test_c_gemini_unit.py -v
"""

import importlib
import sys
import types
import wave

import numpy as np
import pytest

from app.candidates import c_gemini


@pytest.mark.parametrize("code, expected", [
    ("de", "de"), ("de-DE", "de"), ("en_US", "en"), ("deu", "de"),
    ("German", "de"), ("Englisch", "en"), ("tr", "tr"),
])
def test_language_codes(code, expected):
    assert c_gemini.to_gemini_language(code) == expected


@pytest.mark.parametrize("bad", ["", "  ", "xyz123", "d"])
def test_invalid_language_codes(bad):
    with pytest.raises(ValueError):
        c_gemini.to_gemini_language(bad)