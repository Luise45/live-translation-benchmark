import importlib
import threading
import time
import wave
from datetime import timedelta
from types import SimpleNamespace
import numpy as np
import pytest

MODULE = "app.integrations.i_googleC_stt"
mod = importlib.import_module(MODULE)
LOUD = 1000  
QUIET = 0

# the chunk
def chunk_pcm(amplitude: int) -> bytes:
    return np.full(1600, amplitude, dtype="<i2").tobytes()

# Builds an AudioActivity from a list with 1 s loud, 1 s quiet.
def make_activity(parts, voice_rms: float = 300.0):
    activity = mod.AudioActivity(voice_rms)
    for amplitude, count in parts:
        for _ in range(count):
            activity.add_chunk(chunk_pcm(amplitude), 0.1)
    return activity

# Some tests for AudioActivity

def test_silence_after_finds_the_pause_right_after_the_text_end():
    activity = make_activity([(LOUD, 10), (QUIET, 10), (LOUD, 10)])
    assert activity.silence_after(1.0) == pytest.approx(1.0, abs=1e-6)

def test_silence_after_is_zero_while_the_speaker_keeps_talking():
    activity = make_activity([(LOUD, 10), (QUIET, 10), (LOUD, 10)])
    # the text ends in the middle of the first speech part
    assert activity.silence_after(0.5) == 0.0
    # the text ends in the second speech part
    assert activity.silence_after(2.5) == 0.0

def test_silence_after_beyond_sent_audio_is_zero():
    activity = make_activity([(LOUD, 5)])
    assert activity.silence_after(10.0) == 0.0

  # speech, then 0.4 s silence at the very end of the sent audio
def test_silence_after_counts_a_pause_that_is_still_running():
    activity = make_activity([(LOUD, 10), (QUIET, 4)])
    assert activity.silence_after(1.0) == pytest.approx(0.4, abs=1e-6)


# Tests for PauseSegmenter

def segmenter(pause_ms: int = 300, stable_ms: int = 300):
    return mod.PauseSegmenter(pause_ms, stable_ms)

def test_promotes_stable_text_after_a_pause():
    seg = segmenter()
    seg.observe("hello world", 0.0, 1.0)
    assert seg.poll(0.4, trailing_silence=0.5) == "hello world"
    assert seg.promoted == 1

def test_no_promotion_without_a_pause():
    seg = segmenter()
    seg.observe("hello world", 0.0, 1.0)
    assert seg.poll(1.0, trailing_silence=0.1) is None
    assert seg.promoted == 0

def test_already_sent_words_are_removed_from_later_text():
    seg = segmenter()
    seg.observe("hello world", 0.0, 1.0)
    assert seg.poll(0.4, 0.5) == "hello world"
    # continues, only the new words are visible
    seg.observe("hello world how are you", 1.0, 2.0)
    assert seg.remainder("hello world how are you") == "how are you"
    assert seg.poll(1.4, 0.5) == "how are you"

def test_finish_without_promotion_returns_the_full_text():
    seg = segmenter()
    assert seg.finish("Just one final.") == "Just one final."
    assert seg.mismatches == 0

def test_finish_with_everything_already_sent_returns_empty_text():
    seg = segmenter()
    seg.observe("hello world", 0.0, 1.0)
    seg.poll(0.4, 0.5)
    assert seg.finish("Hello world.") == ""
    assert seg.mismatches == 0

