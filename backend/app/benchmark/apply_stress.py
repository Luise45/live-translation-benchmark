"""
apply_stress.py - Dynamically generates stressed audio variants for
Robustness Check (XY-151).

Reads clean baseline WAV files and produces two stressed variants:
- noise_moderate: background noise at SNR 10 dB
- narrowband_8k: telephony quality (8 kHz, bandpass 300-3400 Hz)

Output goes to testdata/stress_output/ (gitignored).
"""

import argparse
import yaml
import numpy as np
import soundfile as sf
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, resample_poly

# Fixed seed for reproducibility (Metrics PDF Section 18)
SEED = 42

def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)






import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

def apply_telephony(audio_data: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    """
    Simulates telephony quality (Narrowband 8kHz).
    1. Bandpass filter (300 Hz - 3400 Hz)
    2. Downsampling to 8000 Hz
    
    Returns:
        tuple: (filtered_audio_data, target_sample_rate)
    """
    # 1. Bandpass filter (300Hz - 3400Hz)
    low, high = 300, 3400
    nyq = 0.5 * sample_rate
    sos = butter(4, [low/nyq, high/nyq], btype='band', output='sos')
    filtered = sosfiltfilt(sos, audio_data)
    
    # 2. Downsample to 8000 Hz
    target_sr = 8000
    if sample_rate != target_sr:
        # Calculate up/down factors for resample_poly
        gcd = np.gcd(sample_rate, target_sr)
        up = target_sr // gcd
        down = sample_rate // gcd
        filtered = resample_poly(filtered, up, down)
        
    return filtered, target_sr

# Test logic (for local verification)
if __name__ == "__main__":
    print("Telephony function is ready for integration.")