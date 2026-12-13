import pytest

from inksweep import cli, runner


@pytest.mark.parametrize("option, values, error", [
    ("--checkpoint", ["ink9_s24=a"], "ink9_s24"),
    ("--tile", ["hecate=64"], "hecate"),
    ("--stride", ["other=32"], "other"),
    ("--checkpoint", ["ink9_s42=a", "ink9_s42=b"], "duplicate"),
    ("--tile", ["ink9_s42=64", "ink9_s42=71"], "duplicate"),
    ("--stride", ["ink9_s42=31", "ink9_s42=32"], "duplicate"),
    ("--checkpoint", ["ink9_s42=a,,b"], "empty"),
    ("--tile", ["ink9_s42=64,71"], "integer"),
    ("--stride", ["ink9_s42=17,31"], "integer"),
    ("--tile", ["ink9_s42=64.5"], "integer"),
])
def test_invalid_reader_option_stops_before_run(monkeypatch, option, values, error):
    monkeypatch.setattr(runner, "run", lambda *args, **kwargs: pytest.fail("started run"))
    args = ["run", "surface", "--out", "out", "--device", "cpu", "--readers", "ink9_s42"]
    for value in values:
        args.extend([option, value])
    with pytest.raises(SystemExit, match=f"{option}.*{error}"):
        cli.main(args)


@pytest.mark.parametrize("selection, other", [
    (["--recipe", "pherc0343"], "hecate"),
    (["--readers", "custom,ink9_s42", "--plugin", "custom.py"], "custom"),
])
def test_reader_options_preserve_checkpoint_order_and_geometry(monkeypatch, selection, other):
    def capture(surface, out, readers, config, **kwargs):
        assert other in readers
        assert kwargs["explicit_checkpoints"] == {other: ["step=2", "step=1"], "ink9_s42": ["a"]}
        assert kwargs["overrides"] == {"ink9_s42": {"tile": 67, "stride": 23}}
        return dict(timings={}, maps=[])

    monkeypatch.setattr(runner, "run", capture)
    assert cli.main(["run", "surface", "--out", "out", "--device", "cpu", *selection,
                     "--checkpoint", f"{other}=step=2,step=1", "--checkpoint", "ink9_s42=a",
                     "--tile", "ink9_s42=67", "--stride", "ink9_s42=23"]) == 0
