import wave
from io import BytesIO


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    """Create a mono PCM16 WAV file from raw audio samples."""

    if sample_rate <= 0:
        raise ValueError("WAV sample rate must be positive.")

    if not pcm:
        raise ValueError("Cannot create a WAV file from empty PCM audio.")

    if len(pcm) % 2:
        raise ValueError("PCM16 audio contains an incomplete 2-byte sample.")

    buffer = BytesIO()

    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(pcm)

    return buffer.getvalue()
