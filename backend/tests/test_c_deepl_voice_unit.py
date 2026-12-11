"""
Unit tests for candidates/c_deepl_voice.py.

i_deepl_voice.translate() is replaced by a fake, so no API key is needed.
(The integration itself is tested in tests/test_i_deepl_voice_unit.py.)

Run (in folder backend/):
    python -m pytest tests/test_c_deepl_voice_unit.py -v
"""

import importlib
import sys
import types
import wave

import numpy as np
import pytest

from app.candidates import c_deepl_voice


@pytest.mark.parametrize("code, expected", [
    ("de", "de"), ("de-DE", "de"), ("en_US", "en"), ("deu", "de"),
    ("German", "de"), ("Englisch", "en"), ("tr", "tr"),
    ("rus", "ru"), ("Bengali", "bn"), ("et-EE", "et"), ("no", "nb"),
])
def test_language_codes(code, expected):
    assert c_deepl_voice.to_deepl_language(code) == expected


@pytest.mark.parametrize("bad", ["", "  ", "xyz123", "d", "sw"])  # sw: not in DeepL Voice
def test_invalid_language_codes(bad):
    with pytest.raises(ValueError):
        c_deepl_voice.to_deepl_language(bad)