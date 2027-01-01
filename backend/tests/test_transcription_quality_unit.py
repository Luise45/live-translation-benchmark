# Unit tests for transcription with known texts
# uv run pytest -v .\test_transcription_quality_unit.py
import pytest

from app.benchmark.performance_checks.transcription_quality import normalise, wer


def _turn(text: str, source: str, target: str) -> dict:
    # Reference turn as found in the metadata file
    return {
        "source_transcript": text,
        "source_language": source,
        "target_language": target,
    }


def _record(case_id: str, turn: dict, hypothesis: str) -> dict:
    # Successful run: the result repeats the languages of the turn
    return {
        "candidate": "c",
        "case_id": case_id,
        "result": {**turn, "source_transcript": hypothesis},
    }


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


def test_normalise_case_punctuation_numbers():
    # Case, punctuation and decimal separators must not matter.
    assert normalise("Hello,  World!") == "hello world"
    # decimal separators do not matter; every digit is its own token (rule 6)
    assert normalise("159,90 €") == normalise("159.90") == "1 5 9 9 0"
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


@pytest.mark.parametrize(
    "lang, reference, hypothesis",
    [
        ("en", "my number is five eight three", "my number is 583"),
        # alpha2digit turns the ordinal into "31.", the dot must not count as a word
        ("de", "am einunddreißigsten Mai", "am 31 Mai"),
    ],
)
def test_number_words_are_converted(lang, reference, hypothesis):
    turn = _turn(reference, lang, "es")
    result = wer([_record("d_1", turn, hypothesis)], {"d_1": turn})
    assert result["wer"] == 0


def test_failed_turn_marks_its_direction_as_insufficient():
    es = _turn("hola buenos dias", "es", "de")
    de = _turn("guten Tag", "de", "es")
    references = {"d_1": es, "d_2": es, "d_3": de}
    records = [
        _record("d_1", es, "hola buenos dias"),
        # failed run: error and no result
        {"candidate": "c", "case_id": "d_2", "error": "timeout", "result": None},
        _record("d_3", de, "guten Tag"),
    ]
    result = wer(records, references)
    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["by_direction"]["es-de"]["status"] == "INSUFFICIENT_DATA"
    assert result["by_direction"]["es-de"]["cases_without_valid_transcript"] == ["d_2"]
    assert result["by_direction"]["de-es"]["status"] == "VALID"


def test_direction_with_only_failed_runs_is_listed():
    es = _turn("hola", "es", "de")
    records = [{"candidate": "c", "case_id": "d_1", "error": "timeout"}]
    result = wer(records, {"d_1": es})
    assert result["by_direction"]["es-de"]["status"] == "INSUFFICIENT_DATA"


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


# --review points--
# 6 words; vowel signs / virama are combining marks and must stay inside the word
def test_bengali_combining_marks_keep_word_count():
    text = "আমি আজ বাজারে যাচ্ছি ভাত খেতে"
    assert len(normalise(text).split()) == 6
    # one wrong word out of six = 16.7 % (not 7.7 % as with split words)
    out = wer([rec("d1_t01", "আমি আজ বাজারে যাচ্ছি ভাত দেখতে")], {"d1_t01": ref(text)})
    assert out["wer"] == pytest.approx(1 / 6)


def test_turkish_dotted_capital_i():
    assert normalise("İyi günler") == normalise("iyi günler") == "iyi günler"
    out = wer([rec("d1_t01", "iyi günler")], {"d1_t01": ref("İyi günler")})
    assert out["wer"] == 0.0


# vocalised vs plain text is the same words
def test_arabic_vowel_marks_are_ignored():
    assert normalise("مَرْحَبًا بِكُمْ") == normalise("مرحبا بكم") == "مرحبا بكم"
    assert normalise("مرحبـا") == "مرحبا"
    out = wer([rec("d1_t01", "مرحبا بكم")], {"d1_t01": ref("مَرْحَبًا بِكُمْ")})
    assert out["wer"] == 0.0
