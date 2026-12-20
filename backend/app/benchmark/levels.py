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
- resolving case paths (done by the runner)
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
ALLOWED_FIELDS = {
    "cases",
    "speakers",
    "degrade_speakers",
    "repetitions",
    "conditions",
    "checks",
}
SPEAKERS = {"client", "agent"}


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
        raise ValueError(f"Level {name!r} must be a mapping of fields.")  # noqa: TRY004 quiets Ruff preference of TypeError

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
    bad = [
        c for c in cases if not isinstance(c, str) or "/" in c or c.endswith(".json")
    ]
    if bad:
        raise ValueError(
            f"Level {name!r}: cases must be dialogue IDs like d01, not paths: {bad}"
        )

    repetitions = raw.get("repetitions", 1)
    if (
        isinstance(repetitions, bool)
        or not isinstance(repetitions, int)
        or repetitions < 1
    ):
        raise ValueError(f"Level {name!r}: repetitions must be an integer >= 1.")

    checks = raw["checks"] or []
    unknown_checks = [check for check in checks if check not in CHECKS]
    if unknown_checks:
        raise ValueError(f"Level {name!r}: unknown checks: {', '.join(unknown_checks)}")

    defaults = Level(name=name, cases=[])
    speakers = _parse_speakers(raw.get("speakers", defaults.speakers), name, "speakers")
    degrade_speakers = _parse_speakers(
        raw.get("degrade_speakers", defaults.degrade_speakers), name, "degrade_speakers"
    )

    conditions = [_parse_condition(item, name) for item in raw.get("conditions") or []]

    return Level(
        name=name,
        cases=[str(case) for case in cases],
        speakers=list(speakers),
        degrade_speakers=list(degrade_speakers),
        repetitions=repetitions,
        conditions=conditions,
        checks=list(checks),
    )


def _parse_speakers(value: Any, level_name: str, field_name: str) -> list[str]:
    """Check a speaker list; only client and agent are allowed."""
    if not isinstance(value, list) or not value or not set(value) <= SPEAKERS:
        raise ValueError(
            f"Level {level_name!r}: {field_name} must be a non-empty list of {sorted(SPEAKERS)}."
        )
    return list(value)


def _parse_speakers(value: Any, level_name: str, field_name: str) -> list[str]:
    """Check a speaker list; only client and agent are allowed."""
    if not isinstance(value, list) or not value or not set(value) <= SPEAKERS:
        raise ValueError(
            f"Level {level_name!r}: {field_name} must be a non-empty list of {sorted(SPEAKERS)}."
        )
    return list(value)


def _parse_condition(item: Any, level_name: str) -> Condition:
    """Turn one YAML condition entry into a Condition; check the factor name."""
    """Parse and validate the conditions list of a level.

    Checks the structure only: each entry is a mapping with 'factor'
    and 'level', the factor exists in FACTORS, the level is a string,
    and there are no duplicates. The contents of 'params' are NOT
    validated (types, required keys, file paths); errors there only
    show up during the run. Param validation per factor is planned
    in ticket A (data_prep).
    """
    if not isinstance(item, dict) or "factor" not in item or "level" not in item:
        raise ValueError(
            f"Level {level_name!r}: each condition needs factor and level."
        )
    if item["factor"] not in FACTORS:
        raise ValueError(f"Level {level_name!r}: unknown factor {item['factor']!r}")
    if not isinstance(item["level"], str):
        raise ValueError(  # noqa: TRY004 --> quiets Ruff preference of TypeError
            f'Level {level_name!r}: write level in quotes, e.g. level: "02"'
        )
    return Condition(
        factor=item["factor"],
        level=str(item["level"]),
        params=dict(item.get("params") or {}),
    )
