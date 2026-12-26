"""offline tests for the language and audio input to amazon transcribe"""

import struct
import wave
from pathlib import Path

import pytest

from app.integrations.i_aws import open_transcribe_audio, transcribe_language_code


def write_wav(
    path: Path,
    pcm: bytes,
    *,
    sample_rate_hz: int = 16_000,
    channels: int = 1,
    sample_width: int = 2,
) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(sample_width)
        audio.setframerate(sample_rate_hz)
        audio.writeframes(pcm)


@pytest.mark.parametrize(
    ("language", "expected_code"),
    [
        ("en", "en-US"),
        ("ar", "ar-SA"),
        ("bn", "bn-IN"),
        ("et", "et-ET"),
        ("es", "es-ES"),
        ("fr", "fr-FR"),
        ("ru", "ru-RU"),
        ("tr", "tr-TR"),
        ("de", "de-DE"),
        (" en_GB ", "en-GB"),
        ("de-de", "de-DE"),
        ("et-EE", "et-ET"),
        ("ar-XA", "ar-SA"),
    ],
)
def test_transcribe_resolves_source_language(language: str, expected_code: str) -> None:
    assert transcribe_language_code(language) == expected_code


@pytest.mark.parametrize("language", ["", "en-XX"])
def test_transcribe_rejects_unconfigured_language(language: str) -> None:
    with pytest.raises(ValueError, match="Amazon Transcribe streaming language"):
        transcribe_language_code(language)


@pytest.mark.parametrize(
    ("sample_rate_hz", "bytes_per_chunk"),
    [(8_000, 1_600), (16_000, 3_200), (48_000, 9_600)],
)
def test_mono_audio_is_split_into_100_ms_chunks(
    tmp_path: Path, sample_rate_hz: int, bytes_per_chunk: int
) -> None:
    path = tmp_path / "mono.wav"
    signal = struct.pack("<h", 800) * (bytes_per_chunk // 2)
    silence = bytes(bytes_per_chunk)
    write_wav(path, signal + silence, sample_rate_hz=sample_rate_hz)

    with open_transcribe_audio(path) as (info, chunks):
        assert info.sample_rate_hz == sample_rate_hz
        assert info.original_channels == 1
        assert info.duration_seconds == pytest.approx(0.2)
        assert list(chunks) == [signal, silence]


def test_stereo_to_mono_preserves_the_short_final_chunk(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    stereo_frame = struct.pack("<hh", 1000, 600)
    write_wav(path, stereo_frame * 2400, channels=2)

    with open_transcribe_audio(path) as (info, chunks):
        assert info.original_channels == 2
        assert info.frame_count == 2400
        assert info.duration_seconds == pytest.approx(0.15)
        mono_sample = struct.pack("<h", 800)
        assert list(chunks) == [mono_sample * 1600, mono_sample * 800]


@pytest.mark.parametrize(
    ("channels", "sample_width", "sample_rate_hz", "pcm", "error"),
    [
        (3, 2, 16_000, bytes(6), "mono or stereo"),
        (1, 1, 16_000, bytes(1), "PCM16"),
        (1, 2, 7_999, bytes(2), "7999 Hz"),
        (1, 2, 48_001, bytes(2), "48001 Hz"),
        (1, 2, 16_000, b"", "no audio frames"),
    ],
)
def test_invalid_wav_properties_are_rejected_before_streaming(
    tmp_path: Path,
    channels: int,
    sample_width: int,
    sample_rate_hz: int,
    pcm: bytes,
    error: str,
) -> None:
    path = tmp_path / "invalid.wav"
    write_wav(
        path,
        pcm,
        channels=channels,
        sample_width=sample_width,
        sample_rate_hz=sample_rate_hz,
    )

    with pytest.raises(ValueError, match=error):
        with open_transcribe_audio(path):
            pytest.fail("Invalid WAV input was accepted.")


def test_invalid_wav_header_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.wav"
    path.write_bytes(b"not a WAV file")

    with pytest.raises(ValueError, match="Cannot read WAV header"):
        with open_transcribe_audio(path):
            pytest.fail("Invalid WAV header was accepted.")


def test_truncated_audio_fails_when_the_incomplete_chunk_is_read(
    tmp_path: Path,
) -> None:
    path = tmp_path / "truncated.wav"
    first_chunk = bytes(3200)
    write_wav(path, first_chunk + bytes(2))
    path.write_bytes(path.read_bytes()[:-1])

    with open_transcribe_audio(path) as (_, chunks):
        assert next(chunks) == first_chunk
        with pytest.raises(ValueError, match="Truncated WAV data"):
            next(chunks)
