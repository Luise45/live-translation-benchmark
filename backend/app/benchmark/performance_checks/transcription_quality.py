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
# text recognised by the candidate 
HYPOTHESIS_FIELD = "translated_transcript"
# ground-truth text 
REFERENCE_FIELD = "source_transcript"

# Every character that is not a letter, digit or whitespace counts as punctuation.`\w` is Unicode-aware in Python 3, so umlauts / accents are kept.
_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")

"""Normalise a transcript before WER is computed.
    Rules: capitalisation is not a recognition error, Apostrophes are deleted, 
    punctuation becomes space, currency symbols are dropped as well.
    !Differences in Number words and spelling variants count as errors.
    """
def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"['’`´]", "", text)         
    text = _PUNCTUATION.sub(" ", text)          
    return _WHITESPACE.sub(" ", text).strip() 

"""Return corpus-level WER of translated transcript against the source transcript. 
    Corpus-level means: total errors / total reference words over ALL turns.
    """
def wer(records: list[dict], references: dict[str, dict]) -> dict:
    refs: list[str] = []
    hyps: list[str] = []
    n_skipped = 0
 
    for record in records:
        hypothesis = record.get(HYPOTHESIS_FIELD)
        reference = references.get(record.get(TURN_KEY), {}).get(REFERENCE_FIELD)
        # is computed if the required data actually exists. Skipped when: no recognised text, there is no source transcript, not normalised.
        if hypothesis is None or reference is None:
            n_skipped += 1
            continue
 
        ref_norm, hyp_norm = normalise(reference), normalise(hypothesis)
        if not ref_norm:  
            # jiwer raises on empty references
            n_skipped += 1
            continue
 
        refs.append(ref_norm)
        hyps.append(hyp_norm)
 
    if not refs:
        return {"wer": None, "n_turns": 0, "n_skipped": n_skipped}
 
    # Returns a fraction or None 
    out = jiwer.process_words(refs, hyps)
    return {
        "wer": out.wer,
        "n_turns": len(refs),
        "n_skipped": n_skipped,
        "n_ref_words": sum(len(r.split()) for r in refs),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
    }
 
