# Unit tests for transcription with known texts
# uv run pytest -v .\test_transcription_unit.py
import pytest

from app.benchmark.performance_checks.transcription_quality import normalise, wer


# Case, punctuation and decimal separators must not matter.
def test_normalise_case_punctuation_numbers():
    assert normalise("Hello,  World!") == "hello world"
    assert (
        normalise("159,90 €") == normalise("159.90 EUR".replace("EUR", "")) == "159 90"
    )
    assert normalise("Don't") == "dont"


def test_perfect_match_is_zero():
    refs = {"t1": {"source_transcript": "Hello, world."}}
    recs = [{"case_id": "t1", "translated_transcript": "hello world"}]
    assert wer(recs, refs)["wer"] == 0.0


# mean of turns = 0.5, corpus level = 1/10 = 0.1
def test_corpus_level_not_mean_of_turns():
    refs = {
        "t1": {"source_transcript": "yes"},
        "t2": {"source_transcript": "one two three four five six seven eight nine"},
    }
    recs = [
        {"case_id": "t1", "translated_transcript": "no"},
        {
            "case_id": "t2",
            "translated_transcript": "one two three four five six seven eight nine",
        },
    ]
    result = wer(recs, refs)
    assert result["wer"] == pytest.approx(0.1)
    assert result["substitutions"] == 1
    result = wer(recs, refs)
    print(result)  # n_skipped should equal len(recs)
    print(recs[0].keys(), list(refs.items())[:1])


# Empty string is valid output
def test_deletion_and_empty_hypothesis():
    refs = {"t1": {"source_transcript": "a b c d"}}
    out = wer([{"case_id": "t1", "translated_transcript": ""}], refs)
    assert out["wer"] == 1.0 and out["deletions"] == 4


def test_missing_data_is_skipped_not_scored():
    refs = {"t1": {"source_transcript": "a b"}}
    recs = [
        {"case_id": "t1", "source_transcript": None},
        {"case_id": "unknown", "translated_transcript": "x"},
    ]
    out = wer(recs, refs)
    assert out["wer"] is None and out["n_skipped"] == 2
