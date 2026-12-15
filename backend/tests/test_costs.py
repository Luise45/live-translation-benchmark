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


def test_audio_hours_are_billed_per_second():
    config = {
        "stages": {
            "input_audio": {
                "billing": "audio_hours",
                "unit_price": 1.0,
                "currency": "USD",
            }
        }
    }
    result = costs.calculate_costs({"input_audio": {"audio_seconds": 90.0}}, config)
    assert result["stages"]["input_audio"]["cost"] == pytest.approx(90 / 3600)


def test_azure_price_config_bills_input_and_output_audio():
    config = costs.load_price_config("azure_live_interpreter")
    assert set(config["stages"]) == {"input_audio", "output_audio"}
    assert all(stage["billing"] == "audio_hours" for stage in config["stages"].values())


def test_cascade_price_config_has_all_stages():
    config = costs.load_price_config("cascade_deepgram_deepl_elevenlabs")
    assert set(config["stages"]) == {"stt", "mt", "tts"}
    for stage in config["stages"].values():
        assert {"billing", "unit_price", "currency", "source"} <= set(stage)
