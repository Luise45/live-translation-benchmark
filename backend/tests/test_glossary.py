"""Unit tests for glossary loading, the status per run and the runner integration, without APIs."""

import json
import sys

import pytest

from app.benchmark import runner
from app.benchmark.glossary import (
    GlossarySupport,
    glossary_status,
    load_glossary,
)
from app.core.models import BenchmarkCase, BenchmarkConfig, CandidateResult

TERMS = [
    {"de": "Abschlagszahlung", "es": "pago a cuenta", "en": "installment payment"},
    {"de": "Zählerstand", "es": "lectura del contador"},
    {"de": "Vertragsnummer"},
]


def write(tmp_path, content, name="glossary.json"):
    path = tmp_path / name
    path.write_text(
        content if isinstance(content, str) else json.dumps(content),
        encoding="utf-8",
    )
    return path


# Loading and validation


def test_load_glossary_reads_terms_per_language(tmp_path):
    glossary = load_glossary(write(tmp_path, {"terms": TERMS}))
    assert glossary.file == "glossary.json"
    assert glossary.terms_for("de") == [
        "Abschlagszahlung",
        "Zählerstand",
        "Vertragsnummer",
    ]
    assert glossary.terms_for("es") == ["pago a cuenta", "lectura del contador"]
    assert glossary.pairs_for("de", "es") == [
        ("Abschlagszahlung", "pago a cuenta"),
        ("Zählerstand", "lectura del contador"),
    ]
    assert glossary.pairs_for("es", "de")[0] == ("pago a cuenta", "Abschlagszahlung")
    assert glossary.pairs_for("de", "tr") == []


def test_language_codes_are_case_insensitive(tmp_path):
    glossary = load_glossary(write(tmp_path, {"terms": [{"DE": " Zählerstand "}]}))
    assert glossary.terms_for("de") == ["Zählerstand"]


@pytest.mark.parametrize(
    "content, message",
    [
        ("{not json", "not valid JSON"),
        ([], "JSON object"),
        ({"terms": []}, "non-empty list"),
        ({"words": TERMS}, "unknown fields"),
        ({"terms": ["Zählerstand"]}, "must be an object"),
        ({"terms": [{"german": "Zählerstand"}]}, "invalid language code"),
        ({"terms": [{"de": ""}]}, "empty value"),
        (
            {"terms": [{"de": "Zählerstand"}, {"de": "zählerstand"}]},
            "more than one term",
        ),
    ],
)
def test_invalid_glossary_is_rejected_with_reason(tmp_path, content, message):
    with pytest.raises(ValueError, match=message):
        load_glossary(write(tmp_path, content))


def test_missing_glossary_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="cannot be read"):
        load_glossary(tmp_path / "missing.json")


# Status per run


def test_status_is_none_without_glossary():
    assert glossary_status(None, GlossarySupport(stt=True), "de", "es") is None


@pytest.mark.parametrize(
    "support, source, target, stt, translation",
    [
        (GlossarySupport(), "de", "es", "not_supported", "not_supported"),
        (GlossarySupport(stt=True), "de", "es", "applied", "not_supported"),
        (GlossarySupport(stt=True, translation=True), "de", "es", "applied", "applied"),
        (
            GlossarySupport(stt=True, translation=True),
            "de",
            "tr",
            "applied",
            "no_terms",
        ),
        (
            GlossarySupport(stt=True, translation=True),
            "tr",
            "de",
            "no_terms",
            "no_terms",
        ),
    ],
)
def test_status_is_reported_per_stage(
    tmp_path, support, source, target, stt, translation
):
    glossary = load_glossary(write(tmp_path, {"terms": TERMS}))
    status = glossary_status(glossary, support, source, target)
    assert status["file"] == "glossary.json"
    assert status["terms"] == 3
    assert status["stt"] == stt
    assert status["translation"] == translation


def test_status_counts_the_terms_used(tmp_path):
    glossary = load_glossary(write(tmp_path, {"terms": TERMS}))
    status = glossary_status(
        glossary, GlossarySupport(stt=True, translation=True), "de", "es"
    )
    assert status["stt_terms"] == 3
    assert status["translation_terms"] == 2


# Runner integration


def _result():
    return CandidateResult(
        provider="test",
        architecture="s2s",
        source_language="de",
        target_language="es",
        source_transcript="Hallo",
        translated_transcript="Hola",
        translated_audio=None,
        time_to_first_audio_ms=None,
        total_processing_time_ms=1,
        candidate="test",
        model="test",
        input_audio_duration_s=1,
        output_audio_duration_s=None,
        output_sample_rate=None,
        cost_usd=None,
        metadata={},
    )


class PlainCandidate:
    """Candidate without terminology support."""

    name = "plain"

    def translate(self, *args):
        return _result()


class TermCandidate:
    """Candidate that supports terms for recognition and translation."""

    name = "terms"
    glossary_support = GlossarySupport(stt=True, translation=True)

    def __init__(self):
        self.glossary = None

    def set_glossary(self, glossary):
        self.glossary = glossary

    def translate(self, *args):
        return _result()


@pytest.fixture
def fake_candidates(monkeypatch):
    created = {}

    def load(name):
        created[name] = {"plain": PlainCandidate, "terms": TermCandidate}[name]()
        return created[name]

    monkeypatch.setattr(runner, "load_candidate", load)
    return created


def _run(tmp_path, glossary):
    config = BenchmarkConfig(
        candidates=["plain", "terms"],
        cases=[BenchmarkCase("d1_t01", tmp_path / "in.wav", "de", "es")],
        repetitions=1,
        output_dir=tmp_path / "results",
    )
    runner.run_benchmark(config, glossary=glossary)
    (run_dir,) = (tmp_path / "results").iterdir()
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return run_dir, {r["candidate"]: r for r in map(json.loads, lines)}


def test_runner_records_glossary_status_per_candidate(tmp_path, fake_candidates):
    glossary = load_glossary(write(tmp_path, {"terms": TERMS}))
    run_dir, records = _run(tmp_path, glossary)

    assert fake_candidates["terms"].glossary is glossary
    assert records["terms"]["glossary"]["stt"] == "applied"
    assert records["terms"]["glossary"]["translation"] == "applied"
    assert records["plain"]["glossary"]["stt"] == "not_supported"
    assert records["plain"]["glossary"]["translation"] == "not_supported"
    saved = json.loads((run_dir / "glossary.json").read_text(encoding="utf-8"))
    assert saved["terms"][0]["de"] == "Abschlagszahlung"


def test_runner_without_glossary_records_null(tmp_path, fake_candidates):
    run_dir, records = _run(tmp_path, None)
    assert records["plain"]["glossary"] is None
    assert records["terms"]["glossary"] is None
    assert fake_candidates["terms"].glossary is None
    assert not (run_dir / "glossary.json").exists()


def test_declared_support_without_set_glossary_fails_early(tmp_path, monkeypatch):
    class Broken:
        name = "broken"
        glossary_support = GlossarySupport(stt=True)

        def translate(self, *args):
            raise AssertionError("must not be called")

    monkeypatch.setattr(runner, "load_candidate", lambda name: Broken())
    glossary = load_glossary(write(tmp_path, {"terms": TERMS}))
    config = BenchmarkConfig(
        candidates=["broken"],
        cases=[BenchmarkCase("d1_t01", tmp_path / "in.wav", "de", "es")],
        repetitions=1,
        output_dir=tmp_path / "results",
    )
    with pytest.raises(TypeError, match="set_glossary"):
        runner.run_benchmark(config, glossary=glossary)


def test_cli_rejects_invalid_glossary_before_running(tmp_path, monkeypatch, capsys):
    path = write(tmp_path, {"terms": []})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--candidates",
            "mock_s2s",
            "--metadata",
            "x.json",
            "--glossary",
            str(path),
        ],
    )
    monkeypatch.setattr(
        runner, "run_benchmark", lambda *a, **k: pytest.fail("must not run")
    )
    with pytest.raises(SystemExit) as exc_info:
        runner.main()
    assert exc_info.value.code == 2
    assert "non-empty list" in capsys.readouterr().err


def test_csv_has_one_column_per_language_and_empty_cells_for_missing_terms():
    from app.benchmark.glossary import Glossary, to_csv

    glossary = Glossary(
        file="g.json",
        entries=(
            {"de": "Zählerstand", "en": "meter reading"},
            {"de": "Abschlag, monatlich", "es": "pago a cuenta"},
        ),
    )
    assert to_csv(glossary) == (
        'de,en,es\nZählerstand,meter reading,\n"Abschlag, monatlich",,pago a cuenta\n'
    )


def test_csv_command_writes_the_file(tmp_path, monkeypatch, capsys):
    import sys

    from app.benchmark import glossary as glossary_module

    source = write(tmp_path, {"terms": [{"de": "Tarif", "en": "plan"}]})
    target = tmp_path / "glossary.csv"
    monkeypatch.setattr(sys, "argv", ["glossary", str(source), "--csv", str(target)])
    glossary_module.main()
    assert target.read_text(encoding="utf-8") == "de,en\nTarif,plan\n"
    assert "1 terms written" in capsys.readouterr().out


def test_prompt_instruction_has_one_line_per_term_pair():
    from app.benchmark.glossary import prompt_instruction

    assert prompt_instruction(
        [("Tarif", "plan"), ("Zählerstand", "meter reading")]
    ) == (
        'Always translate "Tarif" as "plan".\n'
        'Always translate "Zählerstand" as "meter reading".'
    )
    assert prompt_instruction([]) is None


def test_prompt_support_reports_prompt_instead_of_applied():
    from app.benchmark.glossary import Glossary, GlossarySupport

    glossary = Glossary(file="g.json", entries=({"de": "Tarif", "en": "plan"},))
    support = GlossarySupport(translation=True, translation_via_prompt=True)
    status = glossary_status(glossary, support, "de", "en")
    assert status["translation"] == "prompt"
    assert status["stt"] == "not_supported"


def test_status_uses_base_language_codes():
    from app.benchmark.glossary import Glossary, GlossarySupport

    glossary = Glossary(file="g.json", entries=({"de": "Tarif", "en": "plan"},))
    support = GlossarySupport(stt=True, translation=True)
    status = glossary_status(glossary, support, "de-DE", "en_US")
    assert (status["stt_terms"], status["translation_terms"]) == (1, 1)
    assert (status["stt"], status["translation"]) == ("applied", "applied")


def test_regional_language_codes_are_read_as_base_codes(tmp_path):
    glossary = load_glossary(
        write(tmp_path, {"terms": [{"de-DE": "Tarif", "en-US": "plan"}]})
    )
    assert glossary.pairs_for("de", "en") == [("Tarif", "plan")]


def test_two_regional_codes_of_one_language_in_one_term_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="more than once"):
        load_glossary(
            write(tmp_path, {"terms": [{"en-US": "plan", "en-GB": "tariff"}]})
        )


def test_glossary_rejected_by_a_candidate_leaves_no_run_folder(tmp_path, monkeypatch):
    class Strict(TermCandidate):
        def set_glossary(self, glossary):
            raise ValueError("glossary not accepted")

    monkeypatch.setattr(runner, "load_candidate", lambda name: Strict())
    glossary = load_glossary(write(tmp_path, {"terms": TERMS}))
    config = BenchmarkConfig(
        candidates=["terms"],
        cases=[BenchmarkCase("d1_t01", tmp_path / "in.wav", "de", "es")],
        repetitions=1,
        output_dir=tmp_path / "results",
    )
    with pytest.raises(ValueError, match="not accepted"):
        runner.run_benchmark(config, glossary=glossary)
    assert not (tmp_path / "results").exists()


def test_cli_reports_a_rejected_glossary_without_traceback(
    tmp_path, monkeypatch, capsys
):
    path = write(tmp_path, {"terms": TERMS})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--candidates",
            "mock_s2s",
            "--metadata",
            "x.json",
            "--glossary",
            str(path),
        ],
    )
    monkeypatch.setattr(runner, "load_cases_from_metadata", lambda path: [])

    def reject(*args, **kwargs):
        raise ValueError("GOOGLE_TRANSLATE_GLOSSARY_ID is not set")

    monkeypatch.setattr(runner, "run_benchmark", reject)
    with pytest.raises(SystemExit) as exc_info:
        runner.main()
    assert exc_info.value.code == 2
    assert "GOOGLE_TRANSLATE_GLOSSARY_ID" in capsys.readouterr().err
