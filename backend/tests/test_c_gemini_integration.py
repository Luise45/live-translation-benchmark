"""
Real Gemini integration test.

!!! This test calls the Gemini API and can use credits. !!!

Run it only when you want to check the live integration (in folder backend/):
    uv run --locked python -m pytest tests/test_c_gemini_integration.py -v -s
"""

import os
from pathlib import Path

import pytest

from app.candidates.c_gemini import GeminiCandidate, _load_env

# excluded by: pytest -m "not integration"
pytestmark = pytest.mark.integration

_load_env()  # read GEMINI_API_KEY from .env before the skip check

AUDIO_DIR = Path(__file__).resolve().parents[1] / "app" / "integrations" / "audio"


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY is not set")
@pytest.mark.parametrize(
    "audio_file, source, target",
    [
        ("de_kunde_t1_24k.wav", "de", "en"),
        ("eng_sup_turn1_24k.wav", "en", "de"),
    ],
)
def test_gemini_real_translation(tmp_path, audio_file, source, target):
    audio_path = AUDIO_DIR / audio_file
    if not audio_path.is_file():
        pytest.skip(f"Test audio not found: {audio_path}")

    result = GeminiCandidate().translate(audio_path, source, target)

    # keep the output to listen to it
    out = tmp_path / f"gemini_{source}_{target}.wav"
    out.write_bytes(result.translated_audio)
    print(f"\n{source}->{target}: {result.translated_transcript}")
    print(
        f"TTFA: {result.time_to_first_audio_ms} ms, cost: {result.cost_usd} USD, audio: {out}"
    )

    assert result.candidate == "gemini_s2s"
    assert result.target_language == target
    assert result.translated_audio[:4] == b"RIFF"
    assert result.output_audio_duration_s > 0
