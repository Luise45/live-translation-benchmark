"""
Load test level definitions from configs/levels.yaml.

purpose: read one level ("recipe card"), check it and turn it into a Level
object the runner can work through.

used by:
- benchmark/runner.py

uses:
- configs/levels.yaml
- core/models.py (Level, Condition)
- data_prep/degradations.py (FACTORS, to validate factor names)
- performance_checks/score.py (CHECKS, to validate check names)

does not contain:
- running candidates
- scoring
"""

from pathlib import Path
from typing import Any

import yaml

from app.benchmark.data_prep.degradations import FACTORS
from app.benchmark.performance_checks.score import CHECKS
from app.core.models import Condition, Level

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "levels.yaml"

REQUIRED_FIELDS = ("cases", "checks")
ALLOWED_FIELDS = {"cases", "speakers", "repetitions", "conditions", "checks"}


def load_level(name: str, config_path: Path = DEFAULT_CONFIG) -> Level:
    """Return the level with this name as a Level object.

    Raises ValueError with a clear message for an unknown level, unknown
    factor, unknown check or missing field, before any API call is made.
    """
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if name not in config:
        available = ", ".join(sorted(config)) or "none"
        raise ValueError(f"Unknown level {name!r}. Available: {available}")

    raw = config[name]
    if not isinstance(raw, dict):
        raise ValueError(f"Level {name!r} must be a mapping of fields.")

    missing = [field for field in REQUIRED_FIELDS if field not in raw]
    if missing:
        raise ValueError(f"Level {name!r} is missing: {', '.join(missing)}")

    unknown = set(raw) - ALLOWED_FIELDS
    if unknown:
        raise ValueError(
            f"Level {name!r} has unknown fields: {', '.join(sorted(unknown))}"
        )

    cases = raw["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Level {name!r}: cases must be a non-empty list.")

    repetitions = raw.get("repetitions", 1)
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError(f"Level {name!r}: repetitions must be an integer >= 1.")

    checks = raw["checks"] or []
    unknown_checks = [check for check in checks if check not in CHECKS]
    if unknown_checks:
        raise ValueError(f"Level {name!r}: unknown checks: {', '.join(unknown_checks)}")

    speakers = raw.get("speakers", ["client"])
    if (
        not isinstance(speakers, list)
        or not speakers
        or not all(isinstance(s, str) and s for s in speakers)
    ):
        raise ValueError(f"Level {name!r}: speakers must be a non-empty list of names.")

    conditions = [_parse_condition(item, name) for item in raw.get("conditions") or []]

    return Level(
        name=name,
        cases=[str(case) for case in cases],
        speakers=list(speakers),
        repetitions=repetitions,
        conditions=conditions,
        checks=list(checks),
    )


def _parse_condition(item: Any, level_name: str) -> Condition:
    """Turn one YAML condition entry into a Condition; check the factor name."""
    if not isinstance(item, dict) or "factor" not in item or "level" not in item:
        raise ValueError(
            f"Level {level_name!r}: each condition needs factor and level."
        )
    if item["factor"] not in FACTORS:
        raise ValueError(f"Level {level_name!r}: unknown factor {item['factor']!r}")
    return Condition(
        factor=item["factor"],
        level=str(item["level"]),
        params=dict(item.get("params") or {}),
    )
