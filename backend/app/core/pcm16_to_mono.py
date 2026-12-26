"""Convert raw PCM16 audio to mono without changing the sample rate.

Mono audio already has one channel and is returned unchanged.
For stereo audio, we average the left and right samples at each point in time.

The input contains audio samples only, not a WAV header.
Each sample is a signed 16-bit integer stored in two bytes, least significant byte first.
"""

import numpy as np


def to_mono(pcm_data: bytes, channels: int) -> bytes:
    # pass mono through or average the two channels of each stereo frame
    if channels == 1:
        return pcm_data

    if channels != 2 or len(pcm_data) % 4:
        raise ValueError("Expected complete stereo PCM16 frames.")

    # add the samples as 32-bit integers: 30,000 + 30,000 would overflow a 16-bit integer
    stereo_samples = (
        np.frombuffer(pcm_data, dtype="<i2").reshape(-1, 2).astype(np.int32)
    )
    mono_samples = (stereo_samples[:, 0] + stereo_samples[:, 1]) // 2

    return mono_samples.astype("<i2").tobytes()
