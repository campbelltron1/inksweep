"""Packaging: one version (in ``inksweep.__init__``), recorded in the changelog; the command line answers --version."""
import re
import tomllib
from pathlib import Path

import pytest

import inksweep

ROOT = Path(__file__).resolve().parents[1]


def test_version_has_one_source_and_a_changelog_entry():
    assert re.fullmatch(r"\d+\.\d+\.\d+", inksweep.__version__)
    pyproject = ROOT / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("not a source checkout")
    project = tomllib.loads(pyproject.read_text())["project"]
    assert "version" not in project and "version" in project["dynamic"]
    changelog = ROOT / "CHANGELOG.md"
    assert f"## {inksweep.__version__}" in changelog.read_text()


def test_version_flag(capsys):
    from inksweep import cli

    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"inksweep {inksweep.__version__}"


@pytest.mark.parametrize("command", ["run", "bench"])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cli_rejects_cuda_allocator_cap_on_other_devices(tmp_path, command, device):
    from inksweep import cli

    output = tmp_path / "output"
    with pytest.raises(SystemExit, match="--max-gpu-mem-gb requires a CUDA device"):
        cli.main([command, str(tmp_path / "missing-surface"), "--out", str(output),
                  "--readers", "hecate", "--device", device, "--max-gpu-mem-gb", "2"])
    assert not output.exists()


@pytest.mark.parametrize(
    ("command", "args", "option"),
    [
        ("run", ["--cuda-graphs"], "--cuda-graphs"),
        ("bench", ["--configs", "exact,fast-graphs"], "fast-graphs"),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cli_rejects_cuda_graphs_on_other_devices(tmp_path, command, args, option, device):
    from inksweep import cli

    output = tmp_path / "output"
    with pytest.raises(SystemExit, match=f"{option} requires a CUDA device"):
        cli.main([command, str(tmp_path / "missing-surface"), "--out", str(output),
                  "--readers", "hecate", "--device", device, *args])
    assert not output.exists()
