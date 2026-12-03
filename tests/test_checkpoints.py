from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from inksweep.readers import checkpoints


@pytest.mark.parametrize(
    ("partial", "status", "ranges"),
    [(b"prefixsuffix", None, []), (b"corrupt data", 200, [None]),
     (b"prefixsuffix extra", 200, [None]), (b"prefix", 206, ["bytes=6-"])],
)
def test_fetch_recovers_partial_checkpoint(tmp_path, monkeypatch, partial, status, ranges):
    content = b"prefixsuffix"
    url = "https://example.invalid/model.ckpt"
    checkpoint = checkpoints.Checkpoint(
        "test", url, sha256(content).hexdigest(), "model.ckpt", len(content)
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(partial)

    def respond(request, *, timeout):
        range_header = request.get_header("Range")
        if range_header and len(partial) >= len(content):
            raise HTTPError(url, 416, "Range Not Satisfiable", {}, None)
        response = BytesIO(content[len(partial):] if status == 206 else content)
        response.status = status
        response.headers = {}
        return response

    network = Mock(side_effect=respond)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    with pytest.raises(FileNotFoundError):
        checkpoints.fetch(checkpoint.key, tmp_path, download=False)
    assert part.read_bytes() == partial
    network.assert_not_called()

    path = checkpoints.fetch(checkpoint.key, tmp_path)
    assert path.read_bytes() == content
    assert not part.exists()
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == ranges


@pytest.mark.parametrize(
    ("partial", "with_length", "pinned_size"),
    [(b"", True, True), (b"pre", True, True), (b"pre", True, False), (b"", False, True)],
)
def test_fetch_resumes_short_response(tmp_path, monkeypatch, partial, with_length, pinned_size):
    content = b"prefixsuffix"
    url = "https://example.invalid/model.ckpt"
    checkpoint = checkpoints.Checkpoint(
        "test", url, sha256(content).hexdigest(), "model.ckpt", len(content) if pinned_size else None
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    if partial:
        part.write_bytes(partial)

    split = 6
    first = BytesIO(content[len(partial):split])
    first.status = 206 if partial else 200
    first.headers = {"Content-Length": str(len(content) - len(partial))} if with_length else {}
    second = BytesIO(content[split:])
    second.status = 206
    second.headers = {}
    network = Mock(side_effect=[first, second])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    path = checkpoints.fetch(checkpoint.key, tmp_path)
    assert path.read_bytes() == content
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == [
        "bytes=3-" if partial else None, "bytes=6-"
    ]
    assert not part.exists()
    assert not path.with_suffix(".ckpt.bad").exists()


@pytest.mark.parametrize("body", [b"prefixsuffix", b"prefixbroken"])
def test_fetch_without_response_or_pinned_length(tmp_path, monkeypatch, body):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", None
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    response = BytesIO(body)
    response.status = 200
    response.headers = {}
    network = Mock(return_value=response)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)

    if body == content:
        assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    else:
        with pytest.raises(RuntimeError, match="downloaded file has sha256"):
            checkpoints.fetch(checkpoint.key, tmp_path)
        assert (tmp_path / "model.ckpt.bad").read_bytes() == body
        assert not (tmp_path / "model.ckpt").exists()
    network.assert_called_once()
