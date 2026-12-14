"""
Real Azure Live Interpreter integration test.

!!! This test calls the Azure Speech API and can use credits. !!!

Run it only when you want to check the live integration (in folder backend/):
    uv run --locked python -m pytest tests/test_azure_live_interpreter_integration.py -v -s
"""

import os
from pathlib import Path

import pytest

from app.candidates.c_azure_live_interpreter import (
    AzureLiveInterpreterCandidate,
    _load_env,
)

# excluded by: pytest -m "not integration"
pytestmark = pytest.mark.integration

AUDIO_PATH = (
    Path(__file__).resolve().parents[2] / "testdata" / "audio-de" / "d1.t2.agent.wav"
)


@pytest.fixture
def azure_settings(monkeypatch):
    """Load .env only for this test; monkeypatch restores os.environ afterwards."""
    before = set(os.environ)
    _load_env()
    for name in set(os.environ) - before:
        # Remove first so that monkeypatch removes the variable again after the test.
        monkeypatch.setenv(name, os.environ.pop(name))
    missing = [
        name
        for name in ("AZURE_SPEECH_KEY", "AZURE_SPEECH_ENDPOINT")
        if not os.getenv(name)
    ]
    if not (os.getenv("AZURE_SPEECH_VOICE_EN") or os.getenv("AZURE_SPEECH_VOICE")):
        missing.append("AZURE_SPEECH_VOICE_EN or AZURE_SPEECH_VOICE")
    if missing:
        pytest.skip(f"Not set: {', '.join(missing)}")


def test_azure_real_translation(tmp_path, azure_settings):
    if not AUDIO_PATH.is_file():
        pytest.skip(f"Test audio not found: {AUDIO_PATH}")

    result = AzureLiveInterpreterCandidate().translate(AUDIO_PATH, "de", "en")

    assert result.translated_transcript
    assert result.translated_audio
    assert result.time_to_first_audio_ms is not None

    # keep the output to listen to it
    out = tmp_path / "azure_de_en.wav"
    out.write_bytes(result.translated_audio)
    meta = result.metadata
    print(f"\nde->en: {result.translated_transcript}")
    print(
        f"detected: {meta['detected_source_languages']}, mismatch: {meta['source_language_mismatch']}"
    )
    print(
        f"chunk formats: {meta['output_chunk_formats']}, sample rate: {result.output_sample_rate}"
    )
    print(f"chunks after stop: {meta['audio_chunks_after_stop']}, audio: {out}")
