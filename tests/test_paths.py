from pathlib import Path

import pytest

from inksweep._paths import check_publication


@pytest.mark.parametrize("missing", [False, True])
def test_publication_resolves_only_possible_matches(tmp_path, monkeypatch, missing):
    dest = tmp_path / "refs"
    dest.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(dest, target_is_directory=True)
    target = dest / "last.png"
    if not missing:
        target.touch()
    # The same name occurs twice in the chain, in different directories.
    link = tmp_path / target.name
    link.symlink_to(target)
    source = tmp_path / "source.png"
    source.symlink_to(link)

    resolved = []
    resolve = Path.resolve

    def record(path, *args, **kwargs):
        if path == alias:
            resolved.append(path)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", record)
    outputs = [alias / "first.png", alias / target.name]
    with pytest.raises(ValueError, match="would replace input.*last.png"):
        check_publication(outputs, source, "input", operation="export", include_missing=True)
    assert resolved == [alias]
