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