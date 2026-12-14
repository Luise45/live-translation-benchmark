"""Per-stage cost calculation from usage data and a price configuration."""

from pathlib import Path

import yaml

PRICE_DIR = Path(__file__).parent / "configs" / "prices"

# Billing model -> (usage field, factor that converts the usage into the price unit).
BILLING_MODELS = {
    "audio_minutes": ("audio_seconds", 1 / 60),
    "audio_hours": ("audio_seconds", 1 / 3600),
    "characters_per_thousand": ("characters", 1 / 1_000),
    "characters_per_million": ("characters", 1 / 1_000_000),
    "tokens_per_million": ("tokens", 1 / 1_000_000),
}


def load_price_config(candidate: str, price_dir: Path = PRICE_DIR) -> dict | None:
    """Return the price configuration of a candidate, or None if there is none."""
    path = Path(price_dir) / f"{candidate}.yaml"
    if not path.is_file():
        return None
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, stage in config.get("stages", {}).items():
        if stage.get("billing") not in BILLING_MODELS:
            raise ValueError(
                f"Unknown billing model for stage {name}: {stage.get('billing')}"
            )
    return config


def calculate_costs(usage: dict, config: dict) -> dict:
    """Calculate the cost of each stage and the total per currency.

    A stage without usage data or unit price has cost None, and the result is
    marked incomplete. Different currencies are not converted.
    """
    stages: dict[str, dict] = {}
    totals: dict[str, float] = {}
    complete = True
    for name, price in config["stages"].items():
        field, factor = BILLING_MODELS[price["billing"]]
        used = (usage.get(name) or {}).get(field)
        unit_price = price.get("unit_price")
        cost = (
            None if used is None or unit_price is None else used * factor * unit_price
        )
        stages[name] = {
            "cost": cost,
            "currency": price["currency"],
            "billing": price["billing"],
            "unit_price": unit_price,
        }
        if cost is None:
            complete = False
        else:
            totals[price["currency"]] = totals.get(price["currency"], 0.0) + cost
    return {
        "stages": stages,
        "total_by_currency": totals,
        "complete": complete,
        "prices_retrieved": str(config.get("retrieved")),
    }


def total_usd(costs: dict) -> float | None:
    """Return the total in USD when all stages are priced in USD, otherwise None."""
    if costs["complete"] and set(costs["total_by_currency"]) == {"USD"}:
        return costs["total_by_currency"]["USD"]
    return None
