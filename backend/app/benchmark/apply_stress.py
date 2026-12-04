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

def load_audio(file_path: Path) -> tuple[np.ndarray, int]:
    """Load audio file and convert to mono."""
    # Read audio as float64, always as 2D array (channels, samples)
    audio, sr = sf.read(file_path, dtype='float64', always_2d=True)
    
    # Convert to mono by averaging channels if stereo/multi-channel
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
        
    return audio, sr

def apply_noise(audio_data: np.ndarray, noise_data: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Mix background noise into audio at a specific SNR (Signal-to-Noise Ratio).
    
    Args:
        audio_data: Clean speech signal (1D numpy array).
        noise_data: Background noise signal (1D numpy array).
        snr_db: Target Signal-to-Noise Ratio in decibels (e.g., 10 for moderate noise).
        
    Returns:
        Mixed audio signal with background noise.
    """
    # Ensure noise is at least as long as the audio (loop if necessary)
    if len(noise_data) < len(audio_data):
        repeat_times = (len(audio_data) // len(noise_data)) + 1
        noise_data = np.tile(noise_data, repeat_times)
    
    # Cut noise to exact audio length
    noise_segment = noise_data[:len(audio_data)]

    # Calculate signal power (mean square)
    signal_power = np.mean(audio_data ** 2)
    
    # If audio is completely silent, just return it
    if signal_power == 0:
        return audio_data

    # Calculate target noise power for the given SNR
    # Formula: SNR = 10 * log10(P_signal / P_noise) => P_noise = P_signal / 10^(SNR/10)
    noise_power = signal_power / (10 ** (snr_db / 10))
    
    # Calculate current noise power
    current_noise_power = np.mean(noise_segment ** 2)
    
    # Scale noise to target power
    if current_noise_power > 0:
        scale_factor = np.sqrt(noise_power / current_noise_power)
        noise_segment = noise_segment * scale_factor

    # Mix audio and noise
    mixed = audio_data + noise_segment

    # Prevent clipping (keep peak below 0.99 to avoid distortion)
    peak = np.max(np.abs(mixed))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)

    return mixed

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

def main():
    """Main function to orchestrate the stress testing pipeline."""
    parser = argparse.ArgumentParser(description="Apply stress conditions to baseline audio.")
    parser.add_argument("--config", type=str, required=True, help="Path to the YAML config file.")
    args = parser.parse_args()

    config = load_config(args.config)
    baseline_dirs = config["baseline_dirs"]
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    noise_path = Path(config["noise_source"])
    noise_data, noise_sr = load_audio(noise_path)
    print(f"Loaded noise source: {noise_path.name} (SR: {noise_sr} Hz)")

    # Loop über beide Sprachpaar-Ordner
    for baseline_dir_str in baseline_dirs:
        baseline_dir = Path(baseline_dir_str)
        print(f"\n--- Processing directory: {baseline_dir} ---")
        
        for wav_file in baseline_dir.glob("*.wav"):
            print(f"\nProcessing: {wav_file.name}")
            audio_data, audio_sr = load_audio(wav_file)

            # 1. Apply Moderate Noise (SNR 10 dB)
            noisy_audio = apply_noise(audio_data, noise_data, config["snr_db"])
            noisy_path = output_dir / f"{wav_file.stem}_noise_moderate.wav"
            sf.write(noisy_path, noisy_audio, audio_sr, subtype='PCM_16')
            print(f"  -> Created: {noisy_path.name}")

            # 2. Apply Telephony Effect (8 kHz Narrowband)
            telephony_audio, telephony_sr = apply_telephony(audio_data, audio_sr)
            telephony_path = output_dir / f"{wav_file.stem}_narrowband_8k.wav"
            sf.write(telephony_path, telephony_audio, telephony_sr, subtype='PCM_16')
            print(f"  -> Created: {telephony_path.name}")

    print("\nAll stressed variants generated successfully!")