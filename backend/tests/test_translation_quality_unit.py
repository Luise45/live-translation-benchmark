"""Unit tests for the translation quality checks; COMET is replaced by a fake module."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from app.benchmark.performance_checks import translation_quality as tq


def rec(case_id, text, error=None, candidate="c1", condition=None):
    """Build a record shaped like a results.jsonl line."""
    return {
        "candidate": candidate,
        "condition": condition,
        "case_id": case_id,
        "error": error,
        "result": None if error else {"translated_transcript": text},
    }


def ref(translation, source="Guten Tag."):
    return {"reference_translation": translation, "source_transcript": source}


REFS = {
    "d1_t01": ref("Good morning, my bill is higher."),
    "d1_t02": ref("Could I have your name?"),
}


# chrF


def test_chrf_perfect_translation_is_100():
    records = [rec(c, REFS[c]["reference_translation"]) for c in REFS]
    out = tq.chrf(records, REFS)
    assert out["chrf"] == pytest.approx(100.0)
    assert out["status"] == "VALID"
    assert out["valid_measurements"] == 2
    assert "nc:6" in out["signature"]


def test_chrf_is_lower_for_a_wrong_translation():
    good = tq.chrf([rec("d1_t02", "Could I have your name?")], REFS)
    bad = tq.chrf([rec("d1_t02", "Where is the station?")], REFS)
    assert bad["chrf"] < good["chrf"]


def test_failed_run_blocks_the_score_and_is_counted():
    records = [
        rec("d1_t01", "Good morning, my bill is higher."),
        rec("d1_t02", None, error="RuntimeError: x"),
    ]
    out = tq.chrf(records, REFS)
    assert out["chrf"] is None
    assert out["failed_runs"] == 1
    assert out["cases_without_valid_translation"] == ["d1_t02"]


def test_missing_reference_makes_the_case_insufficient():
    out = tq.chrf([rec("d9_t01", "Hello")], REFS)
    assert out["missing_references"] == 1
    assert out["status"] == "INSUFFICIENT_DATA"
    assert out["chrf"] is None and out["signature"] is None


def test_missing_translation_is_not_scored_as_zero():
    record = rec("d1_t01", "x")
    record["result"] = {}
    out = tq.chrf([record], REFS)
    assert out["missing_measurements"] == 1
    assert out["chrf"] is None


def test_mixed_candidates_raise():
    with pytest.raises(ValueError, match="separately"):
        tq.chrf([rec("d1_t01", "a", candidate="a"), rec("d1_t01", "a")], REFS)


# COMET family


class FakeModel:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def predict(self, samples, batch_size, gpus):
        self.calls.append({"samples": samples, "batch_size": batch_size, "gpus": gpus})
        spans = [[{"text": "x", "severity": "minor"}] for _ in samples]
        return SimpleNamespace(
            scores=[0.8, 0.6][: len(samples)],
            metadata=SimpleNamespace(error_spans=spans),
        )


@pytest.fixture
def fake_comet(monkeypatch):
    """Replace the optional unbabel-comet package with a fake module."""
    loaded = {}
    module = ModuleType("comet")
    module.download_model = lambda name: f"path/{name}"
    module.load_from_checkpoint = lambda path: loaded.setdefault(path, FakeModel(path))
    monkeypatch.setitem(sys.modules, "comet", module)
    monkeypatch.delenv("ALLOW_NON_COMMERCIAL_MODELS", raising=False)
    monkeypatch.delenv("COMET_GPUS", raising=False)
    monkeypatch.delenv("COMET_BATCH_SIZE", raising=False)
    tq._load_comet_model.cache_clear()
    yield loaded
    tq._load_comet_model.cache_clear()


def records_for_refs():
    return [rec(c, REFS[c]["reference_translation"]) for c in REFS]


def test_comet_sends_source_translation_and_reference_on_cpu(fake_comet):
    out = tq.comet(records_for_refs(), REFS)
    (model,) = fake_comet.values()
    call = model.calls[0]
    assert call["gpus"] == 0 and call["batch_size"] == 8
    assert call["samples"][0] == {
        "src": "Guten Tag.",
        "mt": "Good morning, my bill is higher.",
        "ref": "Good morning, my bill is higher.",
    }
    assert out["comet"] == pytest.approx(0.7)
    assert out["model"] == tq.COMET_MODEL
    assert [s["case_id"] for s in out["segment_scores"]] == ["d1_t01", "d1_t02"]


def test_comet_does_not_load_the_model_without_valid_data(fake_comet):
    out = tq.comet([rec("d1_t01", None, error="x")], REFS)
    assert out["comet"] is None and fake_comet == {}


def test_non_commercial_models_need_explicit_permission(fake_comet):
    with pytest.raises(RuntimeError, match="non-commercial"):
        tq.xcomet(records_for_refs(), REFS)
    with pytest.raises(RuntimeError, match="non-commercial"):
        tq.cometkiwi(records_for_refs(), REFS)
    assert fake_comet == {}


def test_cometkiwi_is_reference_free(fake_comet, monkeypatch):
    monkeypatch.setenv("ALLOW_NON_COMMERCIAL_MODELS", "1")
    out = tq.cometkiwi(records_for_refs(), REFS)
    (model,) = fake_comet.values()
    assert all("ref" not in s for s in model.calls[0]["samples"])
    assert out["cometkiwi"] == pytest.approx(0.7)


def test_xcomet_returns_error_spans(fake_comet, monkeypatch):
    monkeypatch.setenv("ALLOW_NON_COMMERCIAL_MODELS", "1")
    out = tq.xcomet(records_for_refs(), REFS)
    assert out["error_spans"][0]["case_id"] == "d1_t01"
    assert out["error_spans"][0]["spans"][0]["severity"] == "minor"


def test_missing_comet_package_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "comet", None)
    tq._load_comet_model.cache_clear()
    with pytest.raises(RuntimeError, match="unbabel-comet"):
        tq.comet(records_for_refs(), REFS)
    tq._load_comet_model.cache_clear()
