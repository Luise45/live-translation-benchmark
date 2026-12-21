"""
Unit tests for benchmark/levels.py (load_level and its validation).

Run (in folder backend/):
    uv run --locked python -m pytest tests/test_levels.py -v
"""

import pytest
import yaml

from app.benchmark.levels import DEFAULT_CONFIG, load_level


def write_config(tmp_path, text):
    path = tmp_path / "levels.yaml"
    path.write_text(text, encoding="utf-8")
    return path


VALID = """
single_factor:
  cases: [d01]
  repetitions: 1
  conditions:
    - factor: noise
      level: moderate
      params: {snr_db: 10}
  checks: [latency]
"""


def test_valid_level_loads(tmp_path):
    level = load_level("single_factor", write_config(tmp_path, VALID))
    assert level.cases == ["d01"]
    assert level.speakers == ["client", "agent"]
    assert level.degrade_speakers == ["client"]
    assert level.conditions[0].factor == "noise"
    assert level.conditions[0].params == {"snr_db": 10}


def test_speakers_from_config(tmp_path):
    config = VALID.replace(
        "  repetitions: 1",
        "  repetitions: 1\n  speakers: [agent]\n  degrade_speakers: [client, agent]",
    )
    level = load_level("single_factor", write_config(tmp_path, config))
    assert level.speakers == ["agent"]
    assert level.degrade_speakers == ["client", "agent"]


def test_default_config_loads():
    for name in yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")):
        load_level(name)
    assert load_level("repetition_test", DEFAULT_CONFIG).repetitions == 10


def test_unknown_level(tmp_path):
    with pytest.raises(ValueError, match="Unknown level"):
        load_level("nope", write_config(tmp_path, VALID))


def test_unknown_factor(tmp_path):
    config = VALID.replace("factor: noise", "factor: paket_loss")
    with pytest.raises(ValueError, match="unknown factor"):
        load_level("single_factor", write_config(tmp_path, config))


def test_unknown_check(tmp_path):
    config = VALID.replace("checks: [latency]", "checks: [latncy]")
    with pytest.raises(ValueError, match="unknown checks"):
        load_level("single_factor", write_config(tmp_path, config))


def test_missing_field(tmp_path):
    config = "x:\n  cases: [d01.json]\n"
    with pytest.raises(ValueError, match="missing: checks"):
        load_level("x", write_config(tmp_path, config))


@pytest.mark.parametrize("repetitions", ["0", "true"])
def test_invalid_repetitions(tmp_path, repetitions):
    config = VALID.replace("repetitions: 1", f"repetitions: {repetitions}")
    with pytest.raises(ValueError, match="repetitions"):
        load_level("single_factor", write_config(tmp_path, config))


@pytest.mark.parametrize("cases", ["[data/d01]", "[d01.json]"])
def test_paths_instead_of_ids(tmp_path, cases):
    config = VALID.replace("cases: [d01]", f"cases: {cases}")
    with pytest.raises(ValueError, match="dialogue IDs"):
        load_level("single_factor", write_config(tmp_path, config))


def test_unquoted_numeric_level(tmp_path):
    config = VALID.replace("level: moderate", "level: 02")
    with pytest.raises(ValueError, match="quotes"):
        load_level("single_factor", write_config(tmp_path, config))


@pytest.mark.parametrize("field", ["speakers", "degrade_speakers"])
@pytest.mark.parametrize("speakers", ["", "client", "[]", "[kunde]"])
def test_invalid_speakers_raise_value_error(tmp_path, field, speakers):
    config = tmp_path / "levels.yaml"
    config.write_text(
        f"test:\n  cases: [d01_t01]\n  {field}: {speakers}\n  checks: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=field):
        load_level("test", config)
