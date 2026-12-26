import wave
from io import BytesIO

import pytest

from app.core.audio_polly import pcm_to_wav


@pytest.mark.parametrize("sample_rate", [16000, 24000])
def test_pcm_to_wav_preserves_audio_and_sample_rate(sample_rate):
    pcm = b"\x01\x00\x02\x00"

    result = pcm_to_wav(pcm, sample_rate)

    with wave.open(BytesIO(result), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == sample_rate
        assert audio.getnframes() == 2
        assert audio.readframes(2) == pcm


@pytest.mark.parametrize(
    ("pcm", "sample_rate", "expected_error"),
    [
        (b"", 16000, "empty PCM audio"),
        (b"\x01", 16000, "incomplete 2-byte sample"),
        (b"\x01\x00", 0, "sample rate must be positive"),
    ],
)
def test_pcm_to_wav_rejects_invalid_input(
    pcm,
    sample_rate,
    expected_error,
):
    with pytest.raises(ValueError, match=expected_error):
        pcm_to_wav(pcm, sample_rate)
