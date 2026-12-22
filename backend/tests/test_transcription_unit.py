# Unit tests for transcription with known texts
# uv run pytest -v .\test_transcription_unit.py
import pytest

from app.benchmark.performance_checks.transcription_quality import normalise, wer


def rec(case_id, text, error=None, candidate="c1", condition=None):
    """Build a record shaped like a results.jsonl line (text under "result")."""
    return {
        "candidate": candidate,
        "condition": condition,
        "case_id": case_id,
        "error": error,
        "result": None if error else {"source_transcript": text},
    }


def ref(text):
    return {"source_transcript": text}


# Case, punctuation and decimal separators must not matter.
def test_normalise_case_punctuation_numbers():
    assert normalise("Hello,  World!") == "hello world"
    assert (
        normalise("159,90 €") == normalise("159.90 EUR".replace("EUR", "")) == "159 90"
    )
    assert normalise("Don't") == "dont"


def test_perfect_match_is_zero():
    out = wer(
        [rec("d1.t1.client", "hello world")], {"d1.t1.client": ref("Hello, world.")}
    )
    print(
        wer(
            [rec("d1.t1.client", "hello world")], {"d1.t1.client": ref("Hello, world.")}
        )
    )
    assert out["wer"] == 0.0 and out["status"] == "VALID"


# mean of turns = 0.5, corpus level = 1/10 = 0.1
def test_corpus_level_not_mean_of_turns():
    # mean of turns = 0.5, corpus level = 1/10 = 0.1
    nine = "one two three four five six seven eight nine"
    refs = {"d1.t1.client": ref("yes"), "d1.t2.client": ref(nine)}
    out = wer([rec("d1.t1.client", "no"), rec("d1.t2.client", nine)], refs)
    assert out["wer"] == pytest.approx(0.1)
    assert out["substitutions"] == 1
    assert out["wer"] == pytest.approx(0.1)
    assert out["substitutions"] == 1


def test_repetitions_count_as_separate_turns():
    refs = {"d1.t1.client": ref("a b")}
    out = wer([rec("d1.t1.client", "a b"), rec("d1.t1.client", "a x")], refs)
    assert out["valid_measurements"] == 2
    assert out["wer"] == pytest.approx(1 / 4)


# Empty string is valid output
def test_empty_hypothesis_is_all_deletions():
    out = wer([rec("d1.t1.client", "")], {"d1.t1.client": ref("a b c d")})
    assert out["wer"] == 1.0 and out["deletions"] == 4


def test_missing_reference_makes_case_insufficient():
    out = wer([rec("d1.t1.client", "x")], {})
    assert out["missing_references"] == 1
    assert out["cases_without_valid_transcript"] == ["d1.t1.client"]
    assert out["status"] == "INSUFFICIENT_DATA"


def test_one_case_without_valid_data_blocks_score():
    refs = {"d1.t1.client": ref("a b"), "d1.t2.client": ref("c d")}
    out = wer([rec("d1.t1.client", "a b"), rec("d1.t2.client", None, error="x")], refs)
    assert out["wer"] is None
    assert out["cases_without_valid_transcript"] == ["d1.t2.client"]


def test_mixed_candidates_raise():
    with pytest.raises(ValueError):
        wer(
            [
                rec("d1.t1.client", "a", candidate="a"),
                rec("d1.t1.client", "a", candidate="b"),
            ],
            {},
        )
