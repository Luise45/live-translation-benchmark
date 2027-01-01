"""
Audio degradations for robustness and single factor tests.

purpose: change the unmodified turn recording in memory according to one
condition (noise, packet loss, clipping, reverb, volume, narrowband). Same seed
gives the same result, so runs are reproducible.

used by:
- benchmark/runner.py (via degrade)

uses:
- data_prep/audio_io.py
- core/models.py (Condition)

does not contain:
- file output: degraded audio is never stored permanently
- scoring
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.signal import fftconvolve, butter, sosfiltfilt
from pathlib import Path
from app.benchmark.data_prep.audio_io import load_mono, resample

if TYPE_CHECKING:
    from app.core.models import Condition

# All factor functions share this signature: (audio, sample_rate, params, seed) -> audio
Factor = Callable[[np.ndarray, int, dict[str, Any], int], np.ndarray]


# Simple cache to avoid reloading and resampling the same noise file repeatedly.
_NOISE_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _load_noise(noise_path: str, target_sr: int) -> np.ndarray:
    """Load a noise file as mono and resample it to the target sample rate.
    
    Caches the result in memory to speed up repeated calls.
    """
    key = (noise_path, target_sr)
    if key not in _NOISE_CACHE:
        noise, noise_sr = load_mono(Path(noise_path))
        if noise_sr != target_sr:
            noise = resample(noise, noise_sr, target_sr)
        _NOISE_CACHE[key] = noise
    return _NOISE_CACHE[key]


def apply_noise(
    audio: np.ndarray, sr: int, params: dict[str, Any], seed: int
) -> np.ndarray:
    """Mix background noise into the audio at a target SNR.

    params: snr_db, noise_path.
    The noise is resampled to the speech sample rate and starts at a random
    offset derived from the seed. The mix is scaled down if its peak would clip.
    """
    snr_db = params["snr_db"]
    noise_path = params["noise_path"]
    
    # 1. Load and resample noise (Bugfix #1)
    noise = _load_noise(noise_path, sr)
    
    # Ensure noise is at least as long as the audio
    if len(noise) < len(audio):
        repeat_times = (len(audio) // len(noise)) + 1
        noise = np.tile(noise, repeat_times)
        
    # 2. Random start offset (Bugfix #2)
    rng = np.random.default_rng(seed)
    max_start = len(noise) - len(audio)
    start_idx = rng.integers(0, max_start + 1) if max_start > 0 else 0
    noise_segment = noise[start_idx : start_idx + len(audio)]
    
    # 3. Calculate SNR and scale noise
    signal_power = np.mean(audio**2)
    if signal_power == 0:
        return audio.copy() # Don't add noise to silence
        
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    current_noise_power = np.mean(noise_segment**2)
    
    if current_noise_power > 0:
        scale_factor = np.sqrt(target_noise_power / current_noise_power)
        noise_segment = noise_segment * scale_factor
        
    # 4. Mix and prevent clipping
    mixed = audio + noise_segment
    peak = np.max(np.abs(mixed))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
        
    return mixed


def apply_packet_loss(
    audio: np.ndarray, sr: int, params: dict[str, Any], seed: int
) -> np.ndarray:
    """Drop packets at random and fill them with silence (no concealment).

    params: loss_rate (e.g. 0.02), packet_ms (e.g. 20).
    """
    loss_rate = params["loss_rate"]
    packet_ms = params["packet_ms"]
    
    if loss_rate <= 0:
        return audio
        
    # Calculate packet size in samples
    size = sr * packet_ms // 1000
    if size == 0:
        return audio
        
    # Calculate total number of packets (ceiling division)
    num_packets = -(-len(audio) // size)
    
    # Use the seed for reproducible random packet drops
    rng = np.random.default_rng(seed)
    dropped = rng.random(num_packets) < loss_rate
    
    out = audio.copy()
    # Zero out the dropped packets
    for idx in np.flatnonzero(dropped):
        out[idx * size: (idx + 1) * size] = 0.0
        
    return out


def apply_clipping(
    audio: np.ndarray, sr: int, params: dict[str, Any], seed: int
) -> np.ndarray:
    """Overdrive the signal so that a target share of samples is clipped.

    params: clip_fraction (e.g. 0.01).
    """
    clip_fraction = params["clip_fraction"]
    if clip_fraction <= 0:
        return audio
        
    # Find the threshold where clip_fraction of the absolute samples exceed it.
    # Example: if clip_fraction is 0.10, we find the value that 10% of samples are louder than.
    thresh = np.quantile(np.abs(audio), 1 - clip_fraction)
    
    # Calculate the gain needed to push that threshold exactly to 1.0.
    # max(..., 1e-9) prevents division by zero if the audio is completely silent.
    gain = 1.0 / max(thresh, 1e-9)
    
    # Amplify the signal and hard-clip it to the [-1.0, 1.0] range.
    return np.clip(audio * gain, -1.0, 1.0)


def _make_rir(sr: int, rt60_s: float, drr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Generate a synthetic Room Impulse Response (RIR).
    
    Creates an exponentially decaying noise tail with a direct sound spike.
    """
    n = int(sr * rt60_s * 1.2)
    t = np.arange(n) / sr
    # Exponentially decaying noise
    tail = rng.normal(0, 1, n) * np.exp(-6.908 * t / rt60_s)
    # Leave the first 5ms after the direct sound free
    tail[: int(0.005 * sr)] = 0.0
    # Scale to achieve the desired Direct-to-Reverberant Ratio (DRR)
    tail *= np.sqrt(10 ** (-drr_db / 10) / np.sum(tail**2))
    # Direct sound (energy = 1)
    tail[0] = 1.0
    return tail


def apply_reverb(
    audio: np.ndarray, sr: int, params: dict[str, Any], seed: int
) -> np.ndarray:
    """Add room reverberation with a synthetic room impulse response.

    params: rt60_s, drr_db. Output keeps the original length.
    """
    rt60_s = params["rt60_s"]
    drr_db = params["drr_db"]
    
    # Optional: Use a measured RIR if provided, otherwise synthesize one
    rir_path = params.get("rir_path")
    rng = np.random.default_rng(seed)
    
    if rir_path:
        # If a path is provided, we would load it here. 
        # For now, we fall back to synthetic to keep it simple, 
        # or you can implement load_mono here if needed later.
        rir = _make_rir(sr, rt60_s, drr_db, rng)
    else:
        rir = _make_rir(sr, rt60_s, drr_db, rng)
        
    # Convolve audio with RIR and cut to original length
    wet = fftconvolve(audio, rir)[: len(audio)]
    
    # Scale back to original peak level so only the reverb varies, not the volume
    original_peak = np.max(np.abs(audio))
    wet_peak = np.max(np.abs(wet))
    if wet_peak > 1e-9:
        wet *= original_peak / wet_peak
        
    return wet


def apply_volume(
    audio: np.ndarray, sr: int, params: dict[str, Any], seed: int
) -> np.ndarray:
    """Make the signal quieter: peak-normalize, then apply a gain.

    params: gain_db (negative, e.g. -20).
    """
    gain_db = params["gain_db"]
    
    # 1. Peak-normalize to -1 dBFS first (same logic as make_variants.py)
    peak = np.max(np.abs(audio))
    if peak == 0:
        return audio
    normalized = audio * (10 ** (-1.0 / 20) / peak)
    
    # 2. Apply the target gain
    return normalized * (10 ** (gain_db / 20))


def apply_narrowband(
    audio: np.ndarray, sr: int, params: dict[str, Any], seed: int
) -> np.ndarray:
    """Simulate telephone quality: band-pass 300-3400 Hz and 8 kHz sampling.

    Returns audio at the original sample rate, so all factors share one signature.
    """
    original_len = len(audio)
    
    # Pad very short audio to at least 100 samples to prevent ValueError in filter
    if original_len < 100:
        audio = np.pad(audio, (0, 100 - original_len))

    # 1. Bandpass filter (300 Hz - 3400 Hz)
    low, high = 300, 3400
    nyq = 0.5 * sr
    
    if high < nyq:
        sos = butter(4, [low / nyq, high / nyq], btype="band", output="sos")
        audio = sosfiltfilt(sos, audio)

    # 2. Downsample to 8 kHz, then upsample back to original sr
    # This simulates the 8 kHz sampling rate while keeping the array length compatible.
    if sr != 8000:
        audio_8k = resample(audio, sr, 8000)
        audio = resample(audio_8k, 8000, sr)

    # Return exactly the original length
    return audio[:original_len]


# Lookup table: factor name in levels.yaml -> function
FACTORS: dict[str, Factor] = {
    "noise": apply_noise,
    "packet_loss": apply_packet_loss,
    "clipping": apply_clipping,
    "reverb": apply_reverb,
    "volume": apply_volume,
    "narrowband": apply_narrowband,
}


# Required params per factor. load_level() checks condition.params against
# this, so a typo or a missing value fails BEFORE any API call costs money.
# narrowband needs no params -> empty set.
REQUIRED_PARAMS: dict[str, frozenset[str]] = {
    "noise": frozenset({"snr_db", "noise_path"}),
    "packet_loss": frozenset({"loss_rate", "packet_ms"}),
    "clipping": frozenset({"clip_fraction"}),
    "reverb": frozenset({"rt60_s", "drr_db"}),
    "volume": frozenset({"gain_db"}),
    "narrowband": frozenset(),
}


def degrade(audio: np.ndarray, sr: int, condition: Condition, seed: int) -> np.ndarray:
    """Look up the condition's factor in FACTORS and apply it with its params."""
    if condition.factor not in FACTORS:
        raise ValueError(
            f"Unknown degradation factor: {condition.factor!r}. "
            f"Available: {sorted(FACTORS)}"
        )
    return FACTORS[condition.factor](audio, sr, condition.params, seed)
