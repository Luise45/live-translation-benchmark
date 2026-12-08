"""
Cut full dialogue recordings into turn files using Audacity labels.

purpose: preparation step, run manually once per dialogue. Writes one
24 kHz mono WAV per labelled turn.

used by:
- command line (manual preparation)

uses:
- data_prep/audio_io.py

does not contain:
- degradations
- anything the runner calls during a benchmark run
"""