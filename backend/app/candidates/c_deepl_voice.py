"""
DeepL Voice API as a Speech-to-Speech benchmark candidate.

purpose:
connects the benchmark (core/interfaces.py) with the DeepL Voice integration
(integrations/i_deepl_voice.py). The file does four things:

1. Bring audio into the DeepL format (16 kHz, mono, PCM16 WAV)
2. Convert language codes (benchmark code -> DeepL code)
3. Call i_deepl_voice.translate()
4. Build the shared CandidateResult (+ cost from configs/prices/deepl_voice_s2s.yaml)

used by:
- benchmark/runner.py

uses:
- integrations/i_deepl_voice.py (API communication)
- benchmark/costs.py (price configuration)
- core/interfaces.py, core/models.py

does not contain:
- REST / WebSocket code (belongs in i_deepl_voice.py)
- scoring
"""

import tempfile
import time
import wave
from math import gcd
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from scipy.signal import resample_poly

from app.benchmark.costs import calculate_costs, load_price_config, total_usd
from app.core.interfaces import Candidate
from app.core.models import CandidateResult


MODEL = "deepl-voice-api"

# Format that i_deepl_voice.translate() expects
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPWIDTH = 2  # PCM16 = 2 bytes per sample