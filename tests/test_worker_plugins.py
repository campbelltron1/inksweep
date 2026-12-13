"""Parallel sweeps must not mix versions of a reader plugin."""
import os
import pickle

import pytest

from inksweep import runner
from inksweep.sweep import SweepConfig
from test_sweep import fake_spec, surface_of, synthetic_volume

SOURCE = """from test_sweep import fake_spec
READER = fake_spec().with_options(forward=lambda m, x: m(x) + 0)
"""


def plan(tmp_path, monkeypatch, plugin, reader="fake"):
    factories = []

    def dispatch(factory, *args, **kwargs):
        factories.append(pickle.loads(pickle.dumps(factory)))
        return []

    monkeypatch.setattr(runner, "run_parallel", dispatch)
    monkeypatch.setattr(runner, "software", lambda: {})
    monkeypatch.setattr(runner.iox, "open_surface", lambda *a, **kw: surface_of(synthetic_volume()))
    checkpoint = tmp_path / "weights"
    checkpoint.touch()
    runner.run("synthetic", str(tmp_path / "run"), [reader], SweepConfig(depths=[0]),
               devices=["cpu", "cpu"], plugins=[str(plugin)], explicit_checkpoints={reader: [str(checkpoint)]})
    return factories[0]


def test_worker_checks_source_on_each_rebuild(tmp_path, monkeypatch):
    plugin = tmp_path / "reader.py"
    plugin.write_text(SOURCE)
    factory = plan(tmp_path, monkeypatch, plugin)
    stamp = plugin.stat()
    assert factory()[0].forward(lambda x: x, 1) == 1
    plugin.write_text(SOURCE.replace("+ 0", "+ 2"))
    os.utime(plugin, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match="fake.*plugin"):
        factory()


def test_worker_checks_planned_key_before_first_rebuild(tmp_path, monkeypatch):
    plugin = tmp_path / "reader.py"
    plugin.write_text(SOURCE + "import os\nREADER_RESUME_KEY = os.environ['INK_TEST_KEY']\n")
    monkeypatch.setenv("INK_TEST_KEY", "one")
    factory = plan(tmp_path, monkeypatch, plugin)
    monkeypatch.setenv("INK_TEST_KEY", "two")
    with pytest.raises(ValueError, match="fake.*plugin"):
        factory()


@pytest.mark.parametrize("shadow", [True, False])
def test_worker_checks_only_selected_plugins(tmp_path, monkeypatch, shadow):
    plugin = tmp_path / "reader.py"
    renamed = SOURCE.replace("with_options(", "with_options(name='hecate', ")
    plugin.write_text(SOURCE if shadow else renamed)
    factory = plan(tmp_path, monkeypatch, plugin, "hecate")
    if shadow:
        plugin.write_text(SOURCE + "# unrelated edit\n")
        assert factory()[0].name == "hecate"
    plugin.write_text(renamed if shadow else SOURCE)
    with pytest.raises(ValueError, match="hecate.*plugin"):
        factory()


def test_worker_accepts_untracked_plugin(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "load_plugin", lambda target: fake_spec())
    factory = plan(tmp_path, monkeypatch, "untracked")
    assert factory()[0].name == "fake"
