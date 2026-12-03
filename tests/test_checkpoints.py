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
