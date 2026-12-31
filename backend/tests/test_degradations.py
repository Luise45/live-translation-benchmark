"""Tests for data_prep/degradations.py. Run: uv run pytest tests/test_degradations.py"""

import numpy as np
import pytest

from app.benchmark.data_prep.degradations import apply_clipping, apply_narrowband, apply_packet_loss, apply_reverb, apply_volume

SR = 24_000


def tone(seconds, freq=440, amp=0.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def test_apply_volume_peak():
    """Volume should normalize to -1 dBFS and then apply the gain."""
    audio = tone(1)
    
    # Apply -20 dB gain
    out = apply_volume(audio, SR, {"gain_db": -20}, 42)
    
    # Calculate peak in dBFS
    peak = np.max(np.abs(out))
    peak_dbfs = 20 * np.log10(peak + 1e-12)
    
    # Original was normalized to -1 dBFS, then -20 dB applied -> -21 dBFS
    assert peak_dbfs == pytest.approx(-21, abs=0.05)


def test_apply_volume_silent_audio():
    """Silent audio should remain silent and not cause division by zero."""
    audio = np.zeros(SR)
    out = apply_volume(audio, SR, {"gain_db": -20}, 42)
    
    assert np.all(out == 0.0)


def test_apply_clipping_hits_target():
    """Clipping should amplify so that about clip_fraction of samples are clipped."""
    rng = np.random.default_rng(0)
    # Generate random audio (mostly small values, some loud ones)
    audio = rng.normal(0, 0.1, SR * 5)
    
    out = apply_clipping(audio, SR, {"clip_fraction": 0.10}, 42)
    
    # Count how many samples are exactly at the clipping boundary (1.0 or -1.0)
    clipped_samples = np.sum(np.abs(out) >= 0.9999)
    measured_fraction = clipped_samples / len(out)
    
    # Should be very close to the requested 10%
    assert measured_fraction == pytest.approx(0.10, abs=0.01)


def test_apply_clipping_silent_audio():
    """Silent audio should remain silent and not cause division by zero."""
    audio = np.zeros(SR)
    out = apply_clipping(audio, SR, {"clip_fraction": 0.10}, 42)
    
    assert np.all(out == 0.0)


def test_apply_packet_loss_drops_packets():
    """Packet loss should zero out random segments of the audio."""
    # Create a long audio signal (10 seconds) so we have enough packets for statistics
    audio = tone(10)
    
    # Apply 10% packet loss with 20ms packets
    out = apply_packet_loss(audio, SR, {"loss_rate": 0.10, "packet_ms": 20}, 42)
    
    # Check that some parts are actually silent (zero)
    # A 20ms packet at 24kHz is 480 samples.
    packet_size = SR * 20 // 1000
    
    # Find the first dropped packet (a block of zeros)
    dropped_found = False
    for i in range(0, len(out) - packet_size, packet_size):
        if np.all(out[i:i+packet_size] == 0.0):
            dropped_found = True
            break
            
    assert dropped_found, "Expected at least one packet to be dropped"


def test_apply_packet_loss_deterministic():
    """Same seed should produce exactly the same packet drops."""
    audio = tone(5)
    params = {"loss_rate": 0.10, "packet_ms": 20}
    
    out1 = apply_packet_loss(audio, SR, params, 42)
    out2 = apply_packet_loss(audio, SR, params, 42)
    
    assert np.array_equal(out1, out2)


def test_apply_reverb_keeps_length_and_peak():
    """Reverb should not change the length or the peak amplitude of the signal."""
    audio = tone(2)
    original_peak = np.max(np.abs(audio))
    
    out = apply_reverb(audio, SR, {"rt60_s": 0.9, "drr_db": -2}, 42)
    
    assert len(out) == len(audio)
    assert np.max(np.abs(out)) == pytest.approx(original_peak, rel=1e-3)


def test_apply_reverb_deterministic():
    """Same seed should produce exactly the same reverb tail."""
    audio = tone(2)
    params = {"rt60_s": 0.5, "drr_db": 0}
    
    out1 = apply_reverb(audio, SR, params, 42)
    out2 = apply_reverb(audio, SR, params, 42)
    
    assert np.array_equal(out1, out2)


def test_apply_narrowband_keeps_length():
    """Narrowband filter and resampling should not change the length of the signal."""
    audio = tone(2)
    out = apply_narrowband(audio, SR, {}, 42)
    assert len(out) == len(audio)


def test_apply_narrowband_removes_high_frequencies():
    """Narrowband should attenuate frequencies well above 3400 Hz."""
    # Use 8000 Hz. 4000 Hz was too close to the 3400 Hz cutoff and 
    # exactly at the Nyquist limit of the 8 kHz downsampling.
    high_freq_audio = tone(1, freq=8000, amp=1.0)
    
    out = apply_narrowband(high_freq_audio, SR, {}, 42)
    
    # Compare RMS energy instead of peak to avoid filter ringing artifacts.
    rms_in = np.sqrt(np.mean(high_freq_audio**2))
    rms_out = np.sqrt(np.mean(out**2))
    
    # The output energy should be less than 10% of the input energy.
    assert rms_out < rms_in * 0.1


def test_apply_narrowband_deterministic():
    """Same seed should produce exactly the same output."""
    audio = tone(2)
    out1 = apply_narrowband(audio, SR, {}, 42)
    out2 = apply_narrowband(audio, SR, {}, 42)
    assert np.array_equal(out1, out2)