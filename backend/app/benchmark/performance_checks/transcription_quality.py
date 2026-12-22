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

import jiwer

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
     if records and any(
        record.get("candidate") != records[0].get("candidate")
        or record.get("condition") != records[0].get("condition")
        for record in records
    ):
        raise ValueError("Evaluate each candidate and condition separately.")

     refs: list[str] = []
     hyps: list[str] = []
     observed_cases: set[str] = set()
     valid_cases: set[str] = set()
     failed = missing = missing_refs = invalid = 0

     for record in records:
         case_id = record.get("case_id")

        # case id links result and reference (XY-382), so it is required
         if not isinstance(case_id, str) or not case_id:
            invalid += 1
            continue
         observed_cases.add(case_id)

        # failed candidate executions carry no transcript
         result = record.get("result")
         if record.get("error") is not None or result is None:
            failed += 1
            continue
         if not isinstance(result, dict):
            invalid += 1
            continue

         hypothesis = result.get(HYPOTHESIS_FIELD)
         if hypothesis is None:
            missing += 1
            continue
         if not isinstance(hypothesis, str):
            invalid += 1
            continue

         reference = references.get(case_id, {}).get(REFERENCE_FIELD)
         ref_norm = normalise(reference) if isinstance(reference, str) else ""
         if not ref_norm:  # WER is undefined for 0 reference words
            missing_refs += 1
            continue

         refs.append(ref_norm)
         hyps.append(normalise(hypothesis))
         valid_cases.add(case_id)

     missing_cases = sorted(observed_cases - valid_cases)
     complete = bool(refs) and not missing_cases
 
     # process_words aggregates over the whole list = corpus level
     out = jiwer.process_words(refs, hyps) if refs else None
     return {
        "wer": out.wer if (out and complete) else None,  # fraction: 0.062 = 6.2 %
        "status": "VALID" if complete else "INSUFFICIENT_DATA",
        "valid_measurements": len(refs),
        "failed_runs": failed,
        "missing_measurements": missing,
        "missing_references": missing_refs,
        "invalid_measurements": invalid,
        "cases_without_valid_transcript": missing_cases,
        # error breakdown helps to see why WER is high
        "n_ref_words": sum(len(r.split()) for r in refs),
        "substitutions": out.substitutions if out else 0,
        "deletions": out.deletions if out else 0,
        "insertions": out.insertions if out else 0,
    }
 
