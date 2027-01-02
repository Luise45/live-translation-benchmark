# Planned run count must match the number of records (offline, MockCandidate).

import wave
from contextlib import nullcontext

import pytest

from app.benchmark import runner
from app.core.models import BenchmarkCase, BenchmarkConfig, Condition


# One client and one agent turn that share a short silent WAV.
def _config(tmp_path, repetitions):
    audio = tmp_path / "turn.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        # 0.1 s of silence
        wav.writeframes(b"\x00\x00" * 1600)
    cases = [
        BenchmarkCase(
            id=speaker,
            audio_path=audio,
            source_language="de",
            target_language="en",
            tags={"speaker": speaker},
        )
        for speaker in ("client", "agent")
    ]
    return BenchmarkConfig(
        candidates=["mock_s2s"],
        cases=cases,
        repetitions=repetitions,
        output_dir=tmp_path / "results",
    )


# Only counting is tested here, so skip the real audio degradation.
def test_planned_runs_match_records(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        runner,
        "_input_audio",
        lambda case, condition, seed: nullcontext(case.audio_path),
    )
    conditions = [
        Condition(factor="noise", level="low", params={}),
        Condition(factor="noise", level="high", params={}),
    ]
    records = runner.run_benchmark(
        _config(tmp_path, repetitions=3),
        conditions=conditions,
        degrade_speakers=["client"],
    )
    # client: 2 conditions, agent: 1 unmodified run, each repeated 3 times
    assert len(records) == 9
    assert "Planned runs: 9" in capsys.readouterr().out


def test_abort_creates_no_run_folder(tmp_path):
    def refuse(plan):
        raise SystemExit("Aborted")

    config = _config(tmp_path, repetitions=1)
    with pytest.raises(SystemExit):
        runner.run_benchmark(config, confirm=refuse)
    assert not config.output_dir.exists()
