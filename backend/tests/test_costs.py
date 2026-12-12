"""Per-stage cost calculation without provider calls."""

import pytest

from app.benchmark import costs

CONFIG = {
    "retrieved": "2026-12-09",
    "stages": {
        "stt": {"billing": "audio_minutes", "unit_price": 0.006, "currency": "USD"},
        "mt": {
            "billing": "characters_per_million",
            "unit_price": 20.0,
            "currency": "USD",
        },
        "tts": {
            "billing": "characters_per_thousand",
            "unit_price": 0.04,
            "currency": "USD",
        },
    },
}
USAGE = {
    "stt": {"audio_seconds": 120.0},
    "mt": {"characters": 500_000},
    "tts": {"characters": 2_000, "audio_seconds": 100.0},
}


def test_costs_are_calculated_per_stage_and_summed():
    result = costs.calculate_costs(USAGE, CONFIG)
    assert result["stages"]["stt"]["cost"] == pytest.approx(0.012)
    assert result["stages"]["mt"]["cost"] == pytest.approx(10.0)
    assert result["stages"]["tts"]["cost"] == pytest.approx(0.08)
    assert result["total_by_currency"] == {"USD": pytest.approx(10.092)}
    assert result["complete"] is True
    assert costs.total_usd(result) == pytest.approx(10.092)


def test_missing_price_marks_result_incomplete():
    config = {
        **CONFIG,
        "stages": {
            **CONFIG["stages"],
            "mt": {**CONFIG["stages"]["mt"], "unit_price": None},
        },
    }
    result = costs.calculate_costs(USAGE, config)
    assert result["stages"]["mt"]["cost"] is None
    assert result["complete"] is False
    assert result["total_by_currency"] == {"USD": pytest.approx(0.092)}
    assert costs.total_usd(result) is None


def test_currencies_are_not_mixed():
    config = {
        **CONFIG,
        "stages": {
            **CONFIG["stages"],
            "mt": {**CONFIG["stages"]["mt"], "currency": "EUR"},
        },
    }
    result = costs.calculate_costs(USAGE, config)
    assert result["total_by_currency"] == {
        "USD": pytest.approx(0.092),
        "EUR": pytest.approx(10.0),
    }
    assert costs.total_usd(result) is None


def test_unknown_billing_model_is_rejected(tmp_path):
    (tmp_path / "x.yaml").write_text(
        "stages:\n  stt:\n    billing: per_call\n    unit_price: 1\n    currency: USD\n"
    )
    with pytest.raises(ValueError, match="billing model"):
        costs.load_price_config("x", tmp_path)


def test_missing_config_returns_none(tmp_path):
    assert costs.load_price_config("unknown", tmp_path) is None


def test_cascade_price_config_has_all_stages():
    config = costs.load_price_config("cascade_deepgram_deepl_elevenlabs")
    assert set(config["stages"]) == {"stt", "mt", "tts"}
    for stage in config["stages"].values():
        assert {"billing", "unit_price", "currency", "source"} <= set(stage)
