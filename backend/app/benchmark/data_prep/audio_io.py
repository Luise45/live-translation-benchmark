"""
Audio input/output helpers for benchmark runs.

purpose: load turn audio as mono float, resample, and hand degraded audio to
candidates as a temporary WAV file that is deleted afterwards.

used by:
- benchmark/runner.py
- data_prep/degradations.py, data_prep/cut.py

does not contain:
- degradations (see degradations.py)
- permanent file output
"""