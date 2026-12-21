"""Runner tests for levels: conditions per speaker, temp files, config errors, old path.

No API calls and no real data: MockCandidate, a mini dialogue in a temp folder,
a mini levels.yaml and a fake degradation (data_prep is still a stub).
"""

import json
import wave
from contextlib import contextmanager

import pytest

from app.benchmark import runner
from app.benchmark.levels import load_level
from app.core.models import BenchmarkCase, BenchmarkConfig


def _write_wav(path, duration_s=0.1, channels=1):
    """Write a short silent PCM16 WAV."""
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b"\x00\x00" * channels * int(24000 * duration_s))


LEVELS_YAML = """
mini:
  cases: [dtest]
  speakers: [client, agent]
  degrade_speakers: [client]
  repetitions: 2
  conditions:
    - {factor: packet_loss, level: "02", params: {loss_rate: 0.02}}
  checks: []

missing_dialogue:
  cases: [d99]
  checks: []
"""


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Mini dialogue with one client and one agent turn; BENCHMARK_DATA_DIR points to it."""
    folder = tmp_path / "data"
    folder.mkdir()
    for name in ("t01_client.wav", "t02_agent.wav"):
        _write_wav(folder / name)
    meta = {
        "dialogue_id": "dtest",
        "turns": [
            {
                "turn_id": "t01",
                "speaker": "client",
                "source_language": "es",
                "target_language": "de",
                "audio_file": "t01_client.wav",
            },
            {
                "turn_id": "t02",
                "speaker": "agent",
                "source_language": "de",
                "target_language": "es",
                "audio_file": "t02_agent.wav",
            },
        ],
    }
    (folder / "dtest.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setenv("BENCHMARK_DATA_DIR", str(folder))
    return folder


@pytest.fixture
def mini_levels(tmp_path, monkeypatch):
    """Runner loads levels from a temp levels.yaml instead of the real one."""
    path = tmp_path / "levels.yaml"
    path.write_text(LEVELS_YAML, encoding="utf-8")
    monkeypatch.setattr(runner, "load_level", lambda name: load_level(name, path))


@pytest.fixture
def fake_degradation(tmp_path, monkeypatch):
    """Replace the data_prep stubs; returns the list of temp files that were created."""
    temp_files = []

    @contextmanager
    def fake_temp_wav(audio, sr):
        path = tmp_path / f"temp_{len(temp_files)}.wav"
        _write_wav(path)
        temp_files.append(path)
        try:
            yield path
        finally:
            path.unlink()

    monkeypatch.setattr(runner, "load_mono", lambda path: ([0.0], 24000))
    monkeypatch.setattr(runner, "degrade", lambda audio, sr, condition, seed: audio)
    monkeypatch.setattr(runner, "temp_wav", fake_temp_wav)
    return temp_files


def _run_dir(results_dir):
    (run_dir,) = results_dir.iterdir()  # exactly one run folder
    return run_dir


def test_level_degrades_only_client_turns(
    data_dir, mini_levels, fake_degradation, tmp_path
):
    records = runner.run_level("mini", ["mock_s2s"], tmp_path / "results")

    client = [r for r in records if r.case_id == "dtest_t01"]
    agent = [r for r in records if r.case_id == "dtest_t02"]
    assert len(client) == 2  # 1 condition x 2 repetitions, no extra unmodified run
    assert all(r.condition.factor == "packet_loss" for r in client)
    assert [r.seed for r in client] == [42, 43]
    assert len(agent) == 2  # unmodified x 2 repetitions
    assert all(r.condition is None and r.seed is None for r in agent)
    assert all(r.error is None for r in records)

    level_json = json.loads((_run_dir(tmp_path / "results") / "level.json").read_text())
    assert level_json["name"] == "mini"


def test_temp_file_deleted_and_copy_kept(
    data_dir, mini_levels, fake_degradation, tmp_path
):
    runner.run_level("mini", ["mock_s2s"], tmp_path / "results", keep_degraded=True)

    assert len(fake_degradation) == 2
    assert not any(path.exists() for path in fake_degradation)
    degraded = _run_dir(tmp_path / "results") / "degraded"
    assert len(list(degraded.glob("*.wav"))) == 2


@pytest.mark.parametrize(
    ("level_name", "message"),
    [("does_not_exist", "Unknown level"), ("missing_dialogue", "d99")],
)
def test_config_error_before_any_candidate_call(
    data_dir, mini_levels, monkeypatch, tmp_path, level_name, message
):
    loaded = []
    monkeypatch.setattr(runner, "load_candidate", loaded.append)

    with pytest.raises(ValueError, match=message):
        runner.run_level(level_name, ["mock_s2s"], tmp_path / "results")

    assert loaded == []
    assert not (tmp_path / "results").exists()


def test_old_path_without_level(data_dir, tmp_path):
    case = BenchmarkCase(
        id="plain",
        audio_path=data_dir / "t01_client.wav",
        source_language="es",
        target_language="de",
    )
    config = BenchmarkConfig(
        candidates=["mock_s2s"], cases=[case], output_dir=tmp_path / "results"
    )

    records = runner.run_benchmark(config)

    assert len(records) == 1
    assert records[0].condition is None and records[0].error is None
    assert records[0].result.input_audio_duration_s == 0.1
    assert not (_run_dir(tmp_path / "results") / "level.json").exists()


def test_mock_rejects_stereo_like_a_provider(tmp_path):
    stereo = tmp_path / "stereo.wav"
    _write_wav(stereo, channels=2)
    case = BenchmarkCase(
        id="stereo", audio_path=stereo, source_language="es", target_language="de"
    )
    config = BenchmarkConfig(
        candidates=["mock_s2s"], cases=[case], output_dir=tmp_path / "results"
    )

    (record,) = runner.run_benchmark(config)

    assert record.result is None
    assert "mono PCM16" in record.error
