"""CLI tests for runner.main(): flags that have no effect must fail early."""

import sys

import pytest

from app.benchmark.runner import main


def _run_cli(monkeypatch, *args: str) -> SystemExit:
    """Call main() with the given CLI args and return the SystemExit."""
    monkeypatch.setattr(sys, "argv", ["runner", "--candidates", "mock_s2s", *args])
    with pytest.raises(SystemExit) as exc_info:
        main()
    return exc_info.value


@pytest.mark.parametrize(
    "extra_args, flag",
    [
        (["--repetitions", "10"], "--repetitions"),
        (["--source", "de"], "--source"),
        (["--target", "es"], "--target"),
    ],
)
def test_level_rejects_ignored_flags(monkeypatch, capsys, extra_args, flag):
    exc = _run_cli(monkeypatch, "--level", "baseline", *extra_args)
    err = capsys.readouterr().err
    assert exc.code == 2
    assert flag in err
    assert "cannot be used with --level" in err


@pytest.mark.parametrize("extra_args", [["--source", "de"], ["--target", "es"]])
def test_metadata_rejects_source_target(monkeypatch, capsys, extra_args):
    exc = _run_cli(monkeypatch, "--metadata", "x.json", *extra_args)
    assert exc.code == 2
    assert "cannot be used with --metadata" in capsys.readouterr().err
