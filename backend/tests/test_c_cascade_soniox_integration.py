"""
Real Soniox cascade integration test.

!!! This test calls the Soniox API and can use credits. !!!

Run it only when you want to check the live integration (in folder backend/):
    uv run --locked python -m pytest tests/test_c_cascade_soniox_integration.py -v -s
"""

import os
from pathlib import Path

import pytest

from app.candidates.c_cascade_soniox import SonioxCascadeCandidate, _load_env

# excluded by: pytest -m "not integration"
pytestmark = pytest.mark.integration

AUDIO_PATH = (
    Path(__file__).resolve().parents[2] / "testdata" / "audio-de" / "d1.t2.agent.wav"
)


@pytest.fixture
def soniox_settings(monkeypatch):
    """Load .env only for this test; monkeypatch restores os.environ afterwards."""
    before = set(os.environ)
    _load_env()
    for name in set(os.environ) - before:
        # Remove first so that monkeypatch removes the variable again after the test.
        monkeypatch.setenv(name, os.environ.pop(name))
    if not os.getenv("SONIOX_API_KEY"):
        pytest.skip("Not set: SONIOX_API_KEY")


def test_soniox_real_translation(tmp_path, soniox_settings):
    if not AUDIO_PATH.is_file():
        pytest.skip(f"Test audio not found: {AUDIO_PATH}")

    result = SonioxCascadeCandidate().translate(AUDIO_PATH, "de", "en")

    assert result.translated_transcript
    assert result.translated_audio
    assert result.time_to_first_audio_ms is not None

    # keep the output to listen to it
    out = tmp_path / "soniox_de_en.wav"
    out.write_bytes(result.translated_audio)
    meta = result.metadata
    print(f"\nde->en: {result.translated_transcript}")
    print(f"TTFA: {result.time_to_first_audio_ms:.0f} ms")
    print(f"completion lag: {meta['completion_lag_ms']} ms")
    print(f"cost: {result.cost_usd} USD")
    print(f"voice: {meta['tts_voice']}, audio: {out}")
