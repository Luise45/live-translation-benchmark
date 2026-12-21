"""
Real DeepL Voice integration test.

!!! This test calls the DeepL Voice API and uses audio minutes (paid). !!!
It needs a paid DeepL API key (not a Free key ending with ':fx').

Run it only when you want to check the live integration (in folder backend/):
    python -m pytest tests/test_c_deepl_voice_integration.py -v -s
Skipped by:
    python -m pytest tests -m "not integration"
"""

import os
from pathlib import Path

import pytest

from app.candidates.c_deepl_voice import DeepLVoiceCandidate, _load_env

_load_env()  # read the key from .env before the skip check

# excluded by: pytest -m "not integration"
pytestmark = pytest.mark.integration

KEY = (os.getenv("DEEPL_VOICE_API_KEY") or os.getenv("DEEPL_API_KEY") or "").strip()
# Baseline dialogue 1 (same files as the Gemini live run). The folder is
# gitignored; another folder can be set with DEEPL_VOICE_TEST_AUDIO_DIR.
AUDIO_DIR = Path(
    os.getenv("DEEPL_VOICE_TEST_AUDIO_DIR")
    or Path(__file__).resolve().parents[2] / "testdata" / "baseline_de_en"
)


@pytest.mark.skipif(
    not KEY or KEY.endswith(":fx"),
    reason="needs a paid DeepL API key in DEEPL_VOICE_API_KEY",
)
@pytest.mark.parametrize(
    "audio_file, source, target",
    [
        ("d1.t2.agent.wav", "de", "en"),
        ("d1.t1.client.wav", "en", "de"),
    ],
)
def test_deepl_voice_real_translation(tmp_path, audio_file, source, target):
    audio_path = AUDIO_DIR / audio_file
    if not audio_path.is_file():
        pytest.skip(f"Test audio not found: {audio_path}")

    result = DeepLVoiceCandidate().translate(audio_path, source, target)

    # keep the output to listen to it
    out = tmp_path / f"deepl_voice_{source}_{target}.wav"
    out.write_bytes(result.translated_audio)
    print(f"\n{source}->{target}: {result.translated_transcript}")
    print(
        f"TTFA: {result.time_to_first_audio_ms} ms, cost: {result.cost_usd} USD, audio: {out}"
    )

    assert result.candidate == "deepl_voice_s2s"
    assert result.target_language == target
    assert result.translated_audio[:4] == b"RIFF"
    assert result.output_audio_duration_s > 0
    assert result.metadata["latency"]["timed_out"] is False
