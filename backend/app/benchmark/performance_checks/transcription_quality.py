"""
Speech recognition quality.

purpose: compare the recognised source text with the reference transcript.

used by:
- performance_checks/score.py

uses:
- jiwer
"""
import importlib
import re
import unicodedata

try:
    jiwer = importlib.import_module("jiwer")
except ModuleNotFoundError:
    jiwer = None

TURN_KEY = "case_id"
# Field with the text recognised by the candidate 
HYPOTHESIS_FIELD = "translated_transcript"
# Field with the ground-truth text 
REFERENCE_FIELD = "source_transcript"

# Every character that is not a letter, digit or whitespace counts as punctuation.
# `\w` is Unicode-aware in Python 3, so umlauts / accents are kept.
_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")

"""Normalise a transcript before WER is computed.
    Rules: capitalisation is not a recognition error, Apostrophes are deleted, 
    punctuation becomes space, currency symbols are dropped as well.
    Differences in Number words and spelling variants count as errors.
    """
def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"['’`´]", "", text)         
    text = _PUNCTUATION.sub(" ", text)          
    return _WHITESPACE.sub(" ", text).strip() 


