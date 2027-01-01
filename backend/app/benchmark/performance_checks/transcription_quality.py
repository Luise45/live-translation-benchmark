"""
Speech recognition quality.
purpose: compare the recognised source text with the reference transcript.
used by:
- performance_checks/evaluate_run.py

uses:
- jiwer
"""

import re
import unicodedata

import jiwer
from text_to_num import alpha2digit

NUMBER_WORD_LANGUAGES = {"en", "de", "es", "fr", "it", "pt", "nl"}
HYPOTHESIS_FIELD = "source_transcript"
REFERENCE_FIELD = "source_transcript"


"""Normalise a transcript before WER is computed.
    Rules: capitalisation is not a recognition error, Apostrophes are deleted, punctuation becomes space, currency symbols are dropped as well.
    !Differences in Number words and spelling variants count as errors.
    Rules:
    1. Unicode NFKC, then lower case. Turkish "İ" lower-cases to "i" + combining
       dot (U+0307); that dot is removed so "İyi" == "iyi".
    2. Deleted (no space): apostrophes ("don't" -> "dont"), zero-width joiners
       (U+200C, U+200D) and optional Arabic vowel marks / tatweel
       (U+064B-U+0652, U+0640), so vocalised and plain Arabic compare equal.
    3. Other punctuation and symbols -> space ("159,90" and "159.90" both become
       "159 90"; "well-known" becomes two words).
    4. Combining marks (Unicode category M) are KEPT: they are part of the word
       in e.g. Bengali or Hindi. Dropping them would split words into pieces.
    5. Whitespace is collapsed and trimmed.
    6. Numbers: digits of other scripts become ASCII digits; if `lang` is one of
       NUMBER_WORD_LANGUAGES, number words become digits ("five eight three" ->
       "5 8 3", "zweitausendfünfundzwanzig" -> "2025"); then EVERY number is split
       into single digits. So "583174", "five eight three one seven four" and
       "58 31 74" all give "5 8 3 1 7 4". Reason: the same recognition must not be
       penalised depending on whether the reference writes digits or words.
       Consequence: each digit counts as one word, so numbers weigh more in WER.

    NOT done on purpose (these still count as errors; known limitations):
    - number words vs. digits ("twenty" vs "20")
    - currency: "19,90 €" vs "19,90 Euro" (the symbol is dropped, the word is not)
    - digit grouping: "583174" vs "58 31 74"
    - spelling variants and filler words

    This is deliberately separate from text_normalization.py (XY-289): that one is
    built for finding facts and changes the word count (e.g. a date becomes one
    token). For WER the word count must stay as spoken.
    """


def normalise(text: str, lang: str | None = None) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("i\u0307", "i")
    # rule 2
    for ch in "'’`´\u200c\u200d\u0640" + "".join(chr(c) for c in range(0x064B, 0x0653)):
        text = text.replace(ch, "")
    # rules 3 and 4
    text = "".join(
        str(unicodedata.decimal(c, c))
        if c.isdigit()
        else c
        if c.isalnum() or c.isspace() or unicodedata.category(c).startswith("M")
        else " "
        for c in text
    )
    text = " ".join(text.split())  # rule 5
    # rule 6
    if lang and lang.split("-")[0].lower() in NUMBER_WORD_LANGUAGES:
        text = alpha2digit(text, lang.split("-")[0].lower())
        text = re.sub(r"[^\w\s]", " ", text)
    return " ".join("".join(f" {c} " if c.isdigit() else c for c in text).split())


# Language direction of one result.
def _direction(result: dict) -> str:
    source, target = result.get("source_language"), result.get("target_language")
    if isinstance(source, str) and source and isinstance(target, str) and target:
        return f"{source}-{target}"
    return "unknown"


def _corpus_wer(refs: list[str], hyps: list[str]) -> dict:
    # Corpus-level WER of already normalised texts
    # process_words aggregates over the whole list = corpus level
    out = jiwer.process_words(refs, hyps)
    return {
        "wer": out.wer,  # fraction: 0.062 = 6.2 %
        "n_ref_words": sum(len(r.split()) for r in refs),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
    }


"""Return corpus-level WER of translated transcript against the source transcript.
    Corpus-level means: total errors / total reference words over ALL turns.
    """


def wer(records: list[dict], references: dict[str, dict]) -> dict:
    """
    Evaluates ONE candidate and ONE condition (same convention as latency).

    Counting (missing data is never scored as 0 or 100 %):
    - failed_runs:          record has an error or no result (candidate failed)
    - missing_measurements: no recognised text (None), e.g. no transcript from the provider
    - missing_references:   case_id without usable reference (absent or empty after normalising)
    - invalid_measurements: no case_id, or a transcript that is not a string
    An EMPTY recognised text ("") is valid: the ASR returned nothing -> all words deleted.

    status is VALID only if at least one turn was scored and every observed case
    has at least one scored turn; otherwise INSUFFICIENT_DATA and "wer" is None.

    by_direction: the same corpus-level WER per language direction ("es-de",
    "de-es", ...), taken from result.source_language / result.target_language.
    Agent and client turns are often in different languages; one pooled number can
    hide weak recognition in one of them. Each direction has its own status.
    "wer" (pooled over all directions) is kept as the overall figure.
    """
    if records and any(
        record.get("candidate") != records[0].get("candidate")
        or record.get("condition") != records[0].get("condition")
        for record in records
    ):
        raise ValueError("Evaluate each candidate and condition separately.")

    scored: list[tuple[str, str, str, str]] = []
    observed_cases: set[str] = set()
    case_direction: dict[str, str] = {}
    failed = missing = missing_refs = invalid = 0

    for record in records:
        case_id = record.get("case_id")

        # case id links result and reference (XY-382), so it is required
        if not isinstance(case_id, str) or not case_id:
            invalid += 1
            continue
        observed_cases.add(case_id)
        # Take the direction from the reference turn, because failed runs have no
        # result. Register it before any `continue` so no case gets lost.
        turn = references.get(case_id, {})
        result = record.get("result")
        direction = _direction(turn)
        if direction == "unknown" and isinstance(result, dict):
            direction = _direction(result)
        case_direction[case_id] = direction

        # failed candidate executions carry no transcript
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

        reference = turn.get(REFERENCE_FIELD)
        # Both sides need the same language, otherwise number words stay words
        lang = turn.get("source_language") or result.get("source_language")
        ref_norm = normalise(reference, lang) if isinstance(reference, str) else ""
        if not ref_norm:  # WER is undefined for 0 reference words
            missing_refs += 1
            continue
        scored.append((case_id, direction, ref_norm, normalise(hypothesis, lang)))

    valid_cases = {case_id for case_id, *_ in scored}
    missing_cases = sorted(observed_cases - valid_cases)
    complete = bool(scored) and not missing_cases

    # per language direction (including directions where nothing could be scored)
    by_direction: dict[str, dict] = {}
    for direction in sorted(
        {d for _, d, _, _ in scored} | set(case_direction.values())
    ):
        items = [(r, h) for _, d, r, h in scored if d == direction]
        dir_missing = sorted(
            c
            for c, d in case_direction.items()
            if d == direction and c not in valid_cases
        )
        dir_complete = bool(items) and not dir_missing
        stats = (
            _corpus_wer([r for r, _ in items], [h for _, h in items]) if items else {}
        )
        by_direction[direction] = {
            "wer": stats["wer"] if dir_complete else None,
            "status": "VALID" if dir_complete else "INSUFFICIENT_DATA",
            "valid_measurements": len(items),
            "cases_without_valid_transcript": dir_missing,
            "n_ref_words": stats.get("n_ref_words", 0),
            "substitutions": stats.get("substitutions", 0),
            "deletions": stats.get("deletions", 0),
            "insertions": stats.get("insertions", 0),
        }

    overall = (
        _corpus_wer([r for *_, r, _ in scored], [h for *_, h in scored])
        if scored
        else {}
    )

    return {
        "wer": overall["wer"] if complete else None,
        "status": "VALID" if complete else "INSUFFICIENT_DATA",
        "valid_measurements": len(scored),
        "failed_runs": failed,
        "missing_measurements": missing,
        "missing_references": missing_refs,
        "invalid_measurements": invalid,
        "cases_without_valid_transcript": missing_cases,
        # error breakdown helps to see why WER is high
        "n_ref_words": overall.get("n_ref_words", 0),
        "substitutions": overall.get("substitutions", 0),
        "deletions": overall.get("deletions", 0),
        "insertions": overall.get("insertions", 0),
        "by_direction": by_direction,
    }
