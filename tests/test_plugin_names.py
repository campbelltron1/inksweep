from pathlib import Path

import pytest

from inksweep import runner
from inksweep.cli import main
from test_sweep import fake_spec


def plugin(path, name):
    path.write_text(
        "from dataclasses import replace\nfrom test_sweep import fake_spec\n"
        f"READER = replace(fake_spec(), name={name!r}, notes={path.stem!r})\n"
    )
    return str(path)


@pytest.mark.parametrize("second_as_module", [False, True])
def test_duplicate_plugin_names(tmp_path, monkeypatch, second_as_module):
    first = plugin(tmp_path / "first.py", "fake")
    second = plugin(tmp_path / "second.py", "fake")
    if second_as_module:
        monkeypatch.syspath_prepend(str(tmp_path))
        second = Path(second).stem
    with pytest.raises(ValueError, match=r"duplicate reader plugin name 'fake'.*first.*second"):
        runner.make_specs(["fake"], [first, second])


def test_duplicate_plugins_rejected_before_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.iox, "open_surface", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "resolve_checkpoints", lambda *args: pytest.fail("resolved checkpoints"))
    first = plugin(tmp_path / "first.py", "fake")
    second = plugin(tmp_path / "second.py", "fake")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="duplicate reader plugin name"):
        main(["run", str(tmp_path / "missing.tif"), "--out", str(out),
              "--readers", "fake", "--plugin", first, "--plugin", second,
              "--device", "cpu", "--no-download", "--no-ensemble"])
    assert not list(out.rglob("*"))


def test_distinct_plugins_preserve_requested_order_and_builtin_override(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "builtin_readers", lambda: {"fake": fake_spec()})
    first = plugin(tmp_path / "first.py", "fake")
    second = plugin(tmp_path / "second.py", "other")
    specs = runner.make_specs(["other", "fake"], [first, second])
    assert [(spec.name, spec.notes) for spec in specs] == [("other", "second"), ("fake", "first")]
