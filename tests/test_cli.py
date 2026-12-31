import pytest

from model_observability.cli import main
from model_observability.runlog import read_run

FILES = ("requests.jsonl", "labels.jsonl", "run.json")


@pytest.mark.parametrize("scenario", ["normal", "degraded"])
def test_two_runs_write_identical_files(scenario, tmp_path):
    for name in ("first", "second"):
        main([scenario, "--requests", "300", "--seed", "9", "--out", str(tmp_path / name)])
    for file in FILES:
        first, second = (tmp_path / name / file for name in ("first", "second"))
        assert first.read_bytes() == second.read_bytes()


def test_default_output_directory_is_named_after_the_scenario(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main(["degraded", "--requests", "300"])
    assert read_run(tmp_path / "runs" / "degraded").metadata["seed"] == 42
    output = capsys.readouterr().out
    assert output.startswith("wrote runs/degraded scenario=degraded seed=42\n")
    assert "after onset" in output


@pytest.mark.parametrize(
    "arguments", [["unknown"], ["normal", "--requests", "0"], ["normal", "--seed", "-1"]]
)
def test_invalid_arguments_exit_with_usage_error(arguments, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    assert not (tmp_path / "runs").exists()
