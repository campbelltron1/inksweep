"""The layers digest in surface.json must cover the complete tree."""
import hashlib
import os
from pathlib import Path

import pytest

from inksweep.io import sha256_file
from inksweep.render import tree_sha256


def test_tree_sha256_preserves_path_order_and_file_links(tmp_path):
    assert tree_sha256(tmp_path) == hashlib.sha256(b"").hexdigest()
    for name in ("0.1", "0/2", "0/10", ".zattrs"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode())
    (tmp_path / "file").symlink_to("0/2")
    (tmp_path / "dir").symlink_to("0", target_is_directory=True)
    (tmp_path / "broken").symlink_to("missing")

    # Sort by path components: the children of 0 come before its sibling 0.1.
    rows = "".join(f"{name}\t{hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()}\n"
                   for name in (".zattrs", "0/10", "0/2", "0.1", "file"))
    assert tree_sha256(tmp_path) == hashlib.sha256(rows.encode()).hexdigest()


@pytest.mark.parametrize("failure", ["root", "subdir", "chunk"])
def test_tree_sha256_propagates_io_errors(tmp_path, monkeypatch, failure):
    level = tmp_path / "0"
    level.mkdir()
    chunk = level / "0.0.0"
    chunk.write_bytes(b"data")
    (tmp_path / ".zattrs").write_bytes(b"{}")
    blocked = {"root": tmp_path, "subdir": level, "chunk": chunk}[failure]
    operation = "stat" if failure == "chunk" else "scandir"
    original = getattr(os, operation)

    def deny(path, *args, **kwargs):
        if Path(path) == blocked:
            raise PermissionError("cannot read layer tree")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, operation, deny)
        with pytest.raises(PermissionError, match="cannot read layer tree"):
            tree_sha256(tmp_path)


def test_sha256_file_crosses_read_boundaries(tmp_path):
    chunk = tmp_path / "0.0.0"
    data = bytes(range(256)) * 1024 + b"tail"
    chunk.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert sha256_file(chunk) == expected
    assert sha256_file(chunk, block=127) == expected


def test_sha256_file_rejects_zero_block(tmp_path):
    chunk = tmp_path / "0.0.0"
    chunk.write_bytes(b"data")
    with pytest.raises(ValueError, match="block"):
        sha256_file(chunk, block=0)
