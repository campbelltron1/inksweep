from hashlib import sha256
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Event, Thread
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from inksweep.readers import checkpoints


@pytest.mark.parametrize("prefix", [b"", b"pre"])
def test_fetch_resumes_after_socket_timeout(tmp_path, monkeypatch, prefix):
    content = b"prefixsuffix"
    requests = []
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested = self.headers.get("Range")
            requests.append(requested)
            offset = int(requested[6:-1]) if requested else 0
            body = content[offset:]
            self.send_response(206 if requested else 200)
            self.send_header("Content-Length", str(len(body)))
            if requested:
                self.send_header("Content-Range", f"bytes {offset}-11/12")
            self.end_headers()
            if len(requests) == 1:
                self.wfile.write(content[offset:6])
                self.wfile.flush()
                release.wait(timeout=5)
            else:
                self.wfile.write(body)

    part = tmp_path / "model.ckpt.part"
    if prefix:
        part.write_bytes(prefix)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert checkpoints._download(
                f"http://127.0.0.1:{server.server_port}/model.ckpt",
                part, timeout=0.5, expected_size=len(content),
                expected_sha256=sha256(content).hexdigest(),
            ) is None
        finally:
            release.set()
            server.shutdown()
            thread.join()

    assert part.read_bytes() == content
    assert requests == ["bytes=3-" if prefix else None, "bytes=6-"]


@pytest.mark.parametrize(
    ("prefix", "interrupted_body", "next_offset"),
    [(b"", b"prefix", 6), (b"pre", b"fix", 6), (b"pre", b"fixsuffix!", 3)],
)
def test_fetch_resumes_interrupted_chunked_response(
    tmp_path, monkeypatch, prefix, interrupted_body, next_offset,
):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", len(content),
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())
    part = tmp_path / "model.ckpt.part"
    if prefix:
        part.write_bytes(prefix)

    class InterruptedResponse(BytesIO):
        def read1(self, size):
            raise IncompleteRead(interrupted_body)

    first = InterruptedResponse()
    first.status = 206 if prefix else 200
    first.headers = {"Content-Range": "bytes 3-11/12"} if prefix else {}
    second = BytesIO(content[next_offset:])
    second.status = 206
    second.headers = {"Content-Range": f"bytes {next_offset}-11/12"}
    network = Mock(side_effect=[first, second])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == [
        "bytes=3-" if prefix else None, f"bytes={next_offset}-",
    ]


@pytest.mark.parametrize("read_error", [IncompleteRead, TimeoutError])
@pytest.mark.parametrize(
    ("prefix", "interrupted_body", "pinned_size", "requests"),
    [
        (b"", b"prefixsuffix", True, [None]),
        (b"pre", b"fixsuffix", True, ["bytes=3-"]),
        (b"old", b"fixsuffix", False, ["bytes=3-", None]),
        (b"", b"prefixsuffix", False, [None]),
        (b"", b"prefixsuffiy", True, [None, None]),
        (b"", b"prefixsuffix!", True, [None, None]),
    ],
)
def test_fetch_checks_digest_after_complete_interrupted_response(
    tmp_path, monkeypatch, prefix, interrupted_body, pinned_size, requests, read_error,
):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(),
        "model.ckpt", len(content) if pinned_size else None,
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    sleep = Mock()
    monkeypatch.setattr(checkpoints.time, "sleep", sleep)
    if prefix:
        (tmp_path / "model.ckpt.part").write_bytes(prefix)

    class InterruptedResponse(BytesIO):
        def read1(self, size):
            if read_error is IncompleteRead:
                raise IncompleteRead(interrupted_body)
            chunk = super().read1(size)
            if chunk:
                return chunk
            raise TimeoutError("response stalled")

    first = InterruptedResponse(interrupted_body)
    first.status = 206 if prefix else 200
    first.headers = {"Content-Range": "bytes 3-11/12"} if prefix else {}
    replacement = BytesIO(content)
    replacement.status = 200
    replacement.headers = {"Content-Length": str(len(content))}
    network = Mock(side_effect=[first, replacement])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == requests
    assert sleep.call_count == len(requests) - 1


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
        response.headers = (
            {"Content-Range": f"bytes {len(partial)}-{len(content) - 1}/{len(content)}"}
            if status == 206 else {}
        )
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
    if partial:
        first.headers["Content-Range"] = f"bytes {len(partial)}-{len(content) - 1}/{len(content)}"
    second = BytesIO(content[split:])
    second.status = 206
    second.headers = {"Content-Range": f"bytes {split}-{len(content) - 1}/{len(content)}"}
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


@pytest.mark.parametrize("content_range", [
    "bytes 3-11/12", "bytes 7-11/12", "bytes 6-invalid", "bytes 6-5/12", "bytes 6-11/11",
    "bytes 6-12/*", "bytes 6-12/13", "bytes 6-8/11", None,
])
@pytest.mark.parametrize("retry_status", [200, 206])
def test_fetch_rejects_invalid_range_before_appending(tmp_path, monkeypatch, content_range, retry_status):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", len(content)
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(content[:6])
    attempted_reads = []

    class InvalidResponse(BytesIO):
        def read1(self, size=-1):
            attempted_reads.append(size)
            return super().read1(size)

    wrong = InvalidResponse(content[3:])
    wrong.status = 206
    wrong.headers = {} if content_range is None else {"Content-Range": content_range}
    correct = BytesIO(content[6:] if retry_status == 206 else content)
    correct.status = retry_status
    correct.headers = {"Content-Range": "bytes 6-11/12"} if retry_status == 206 else {}

    def check_prefix(_):
        assert part.read_bytes() == content[:6]

    network = Mock(side_effect=[wrong, correct])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    backoff = Mock(side_effect=check_prefix)
    monkeypatch.setattr(checkpoints.time, "sleep", backoff)

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == ["bytes=6-", "bytes=6-"]
    assert not attempted_reads
    backoff.assert_called_once_with(5)
    assert not (tmp_path / "model.ckpt.bad").exists()


@pytest.mark.parametrize(("last", "size"), [(11, "12"), (8, "12"), (11, "*")])
def test_fetch_resumes_using_content_range_without_content_length(tmp_path, monkeypatch, last, size):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt"
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(content[:6])
    first = BytesIO(content[6:9])
    first.status = 206
    first.headers = {"Content-Range": f"bytes 6-{last}/{size}"}
    second = BytesIO(content[9:])
    second.status = 206
    second.headers = {"Content-Range": "bytes 9-11/12"}
    network = Mock(side_effect=[first, second])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert [request.args[0].get_header("Range") for request in network.call_args_list] == ["bytes=6-", "bytes=9-"]


@pytest.mark.parametrize(("first_total", "next_range"), [
    ("12", "bytes 6-8/*"),
    ("*", "bytes 6-8/*"),
    ("11", "bytes 6-8/13"),
    ("12", "bytes 6-12/*"),
])
def test_fetch_tracks_advertised_size_until_full_replacement(tmp_path, monkeypatch, first_total, next_range):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt"
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)

    def response(status, body, headers):
        result = BytesIO(body)
        result.status = status
        result.headers = headers
        return result

    if next_range == "bytes 6-8/*":
        continuation = [response(206, content[9:], {"Content-Range": "bytes 9-11/*"})]
        expected_ranges = [None, "bytes=3-", "bytes=6-", "bytes=9-"]
    else:
        continuation = [
            response(200, content[:6], {"Content-Length": "12"}),
            response(206, content[6:], {"Content-Range": "bytes 6-11/*"}),
        ]
        expected_ranges = [None, "bytes=3-", "bytes=6-", None, "bytes=6-"]

    network = Mock(side_effect=[
        response(200, content[:3], {"Content-Length": "11" if first_total == "11" else "12"}),
        response(206, content[3:6], {"Content-Range": f"bytes 3-5/{first_total}"}),
        response(206, content[6:9], {"Content-Range": next_range}),
        *continuation,
    ])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == expected_ranges


@pytest.mark.parametrize("suffix_size", [6, (1 << 22) + 6])
def test_fetch_rolls_back_overlong_range(tmp_path, monkeypatch, suffix_size):
    prefix = b"prefix"
    suffix = b"s" * suffix_size
    content = prefix + suffix
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", len(content)
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(prefix)

    def response(body):
        result = BytesIO(body)
        result.status = 206
        result.headers = {"Content-Range": f"bytes {len(prefix)}-{len(content) - 1}/{len(content)}"}
        return result

    network = Mock(side_effect=[response(suffix + b"extra"), response(suffix)])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)

    def check_prefix(_):
        assert part.read_bytes() == prefix

    backoff = Mock(side_effect=check_prefix)
    monkeypatch.setattr(checkpoints.time, "sleep", backoff)

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == ["bytes=6-", "bytes=6-"]
    backoff.assert_called_once_with(5)
    assert not part.exists()
    assert not (tmp_path / "model.ckpt.bad").exists()


@pytest.mark.parametrize("prefix", [b"", b"pre"])
@pytest.mark.parametrize("oversize", ["declared", "streamed"])
def test_fetch_retries_oversized_full_response(tmp_path, monkeypatch, prefix, oversize):
    content = b"s" * ((1 << 22) + 6)
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", len(content)
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    if prefix:
        part.write_bytes(prefix)

    first = BytesIO(content + b"extra")
    first.status = 200
    first.headers = {"Content-Length": str(len(content) + 5)} if oversize == "declared" else {}
    first.read1 = Mock(wraps=first.read1)
    second = BytesIO(content)
    second.status = 200
    second.headers = {"Content-Length": str(len(content))}
    network = Mock(side_effect=[first, second])
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)

    def check_partial(_):
        if prefix:
            assert part.read_bytes() == prefix
        else:
            assert not part.exists() or part.stat().st_size == 0

    backoff = Mock(side_effect=check_partial)
    monkeypatch.setattr(checkpoints.time, "sleep", backoff)

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    initial_range = "bytes=3-" if prefix else None
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == [
        initial_range, initial_range
    ]
    if oversize == "declared":
        first.read1.assert_not_called()
    else:
        assert [call.args[0] for call in first.read1.call_args_list] == [1 << 22, 7]
    backoff.assert_called_once_with(5)
    assert not part.exists()
    assert not (tmp_path / "model.ckpt.bad").exists()


def test_fetch_only_publishes_verified_bytes(tmp_path, monkeypatch):
    valid = b"expected"
    corrupt = b"tampered"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(valid).hexdigest(), "model.ckpt", len(valid)
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    final = tmp_path / checkpoint.filename
    publish = checkpoints.os.replace
    final_writes = []

    def observe_replace(source, destination):
        publish(source, destination)
        if destination == final:
            final_writes.append(final.read_bytes())

    def response(body):
        result = BytesIO(body)
        result.status = 200
        result.headers = {"Content-Length": str(len(body))}
        return result

    monkeypatch.setattr(checkpoints.os, "replace", observe_replace)
    monkeypatch.setattr(
        checkpoints.urllib.request, "urlopen", Mock(side_effect=[response(corrupt), response(valid)])
    )
    with pytest.raises(RuntimeError, match="downloaded file has sha256"):
        checkpoints.fetch(checkpoint.key, tmp_path)
    assert not final.exists()
    assert final.with_suffix(".ckpt.bad").read_bytes() == corrupt
    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == valid
    assert final_writes == [valid]


def test_concurrent_checkpoint_fetches_share_download(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event

    content = b"expected"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", len(content)
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    start = Barrier(2)
    duplicate_request = Event()

    def respond(request, *, timeout):
        if network.call_count > 1:
            duplicate_request.set()
        duplicate_request.wait(timeout=0.5)
        response = BytesIO(content)
        response.status = 200
        response.headers = {"Content-Length": str(len(content))}
        return response

    network = Mock(side_effect=respond)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    def fetch():
        start.wait(timeout=3)
        return checkpoints.fetch(checkpoint.key, tmp_path).read_bytes()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(fetch)
        second = executor.submit(fetch)
        assert first.result(timeout=5) == second.result(timeout=5) == content
    assert network.call_count == 1


def test_fetch_recovers_complete_partial_with_unknown_size(tmp_path, monkeypatch):
    content = b"complete checkpoint"
    url = "https://example.invalid/model.ckpt"
    checkpoint = checkpoints.Checkpoint("test", url, sha256(content).hexdigest(), "model.ckpt")
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(content)
    network = Mock(side_effect=HTTPError(url, 416, "Range Not Satisfiable", {}, None))
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert not part.exists()
    network.assert_not_called()


@pytest.mark.parametrize("outcome", ["complete", "segmented", "unavailable"])
def test_fetch_restarts_after_rejected_range(tmp_path, monkeypatch, outcome):
    content = b"prefixsuffix"
    filename = "model.ckpt"
    checkpoint = checkpoints.Checkpoint("test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), filename)
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / f"{filename}.part"
    stale = b"x" * len(content)
    part.write_bytes(stale)
    ranges = []

    def respond(request, *, timeout):
        ranges.append(request.get_header("Range"))
        if len(ranges) == 1:
            raise HTTPError(checkpoint.url, 416, "Range Not Satisfiable", {}, None)
        if outcome == "unavailable":
            assert part.read_bytes() == stale
            raise HTTPError(checkpoint.url, 503, "Unavailable", {}, None)
        if len(ranges) == 2:
            response = BytesIO(content[:6] if outcome == "segmented" else content)
            response.status = 200
            response.headers = {"Content-Length": str(len(content))}
        else:
            response = BytesIO(content[6:])
            response.status = 206
            response.headers = {"Content-Range": "bytes 6-11/12"}
        return response

    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", respond)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())
    initial_range = f"bytes={len(stale)}-"
    if outcome == "unavailable":
        with pytest.raises(RuntimeError, match="failed after 5 attempts.*HTTP Error 503"):
            checkpoints.fetch(checkpoint.key, tmp_path)
        assert ranges == [initial_range, None, None, None, None]
        assert part.read_bytes() == stale
        assert not (tmp_path / filename).exists()
    else:
        path = checkpoints.fetch(checkpoint.key, tmp_path)
        assert path.read_bytes() == content
        expected_ranges = [initial_range, None]
        if outcome == "segmented":
            expected_ranges.append("bytes=6-")
        assert ranges == expected_ranges


@pytest.mark.parametrize("status", [401, 404, 410, 416, 408, 429, 503])
def test_fetch_retries_only_recoverable_http_errors(tmp_path, monkeypatch, status):
    content = b"checkpoint"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", size=len(content)
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    stale = b"x" * len(content)
    part.write_bytes(stale)

    response = BytesIO(content)
    response.status = 200
    response.headers = {"Content-Length": str(len(content))}
    error = HTTPError(checkpoint.url, status, "test response", {}, None)
    retryable = status in (408, 429, 503)
    network = Mock(side_effect=[error, response] if retryable else [error] * 5)
    backoff = Mock()
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", backoff)

    if retryable:
        assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
        assert network.call_count == 2
        backoff.assert_called_once_with(5)
    else:
        with pytest.raises(RuntimeError, match=f"HTTP Error {status}"):
            checkpoints.fetch(checkpoint.key, tmp_path)
        assert network.call_count == 1
        backoff.assert_not_called()
        assert part.read_bytes() == stale
    assert all(call.args[0].get_header("Range") is None for call in network.call_args_list)


@pytest.mark.parametrize(
    ("scenario", "ranges"),
    [
        ("stale-prefix", ["bytes=6-", None]),
        ("bad-replacement", ["bytes=6-", None]),
        ("fresh-prefix", [None, "bytes=6-"]),
        ("stale-at-budget", ["bytes=6-"] * 5),
    ],
)
def test_checkpoint_checksum_recovery(tmp_path, monkeypatch, scenario, ranges):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt",
        sha256(content).hexdigest(), "model.ckpt", len(content),
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())
    part = tmp_path / "model.ckpt.part"
    if scenario != "fresh-prefix":
        part.write_bytes(b"stale!")

    requests = []

    def respond(request, *, timeout):
        offset = request.get_header("Range")
        requests.append(offset)
        if scenario == "stale-at-budget" and len(requests) < 5:
            raise OSError("transient failure")
        assert not (tmp_path / "model.ckpt").exists()
        if offset:
            assert offset == "bytes=6-"
            response = BytesIO(content[6:])
            response.status = 206
            response.headers = {"Content-Range": "bytes 6-11/12"}
        else:
            body = {"fresh-prefix": b"stale!", "bad-replacement": b"broken data!"}.get(scenario, content)
            response = BytesIO(body)
            response.status = 200
            response.headers = {"Content-Length": "12"}
        return response

    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", respond)
    bad = tmp_path / "model.ckpt.bad"
    if scenario == "stale-prefix":
        assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
        assert not bad.exists()
    else:
        with pytest.raises(RuntimeError, match="downloaded file has sha256"):
            checkpoints.fetch(checkpoint.key, tmp_path)
        assert bad.read_bytes() == (b"broken data!" if scenario == "bad-replacement" else b"stale!suffix")
        assert not (tmp_path / "model.ckpt").exists()
    assert not part.exists()
    assert requests == ranges


@pytest.mark.parametrize("outcome", ["complete", "exhausted", "stale-prefix"])
def test_fetch_continues_segmented_ranges_without_total(tmp_path, monkeypatch, outcome):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt"
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())
    part = tmp_path / "model.ckpt.part"

    def response(status, body, headers):
        result = BytesIO(body)
        result.status = status
        result.headers = headers
        return result

    if outcome == "stale-prefix":
        part.write_bytes(b"xxx")
        responses = [
            response(206, content[3:9], {"Content-Range": "bytes 3-8/*"}),
            response(206, content[9:], {"Content-Range": "bytes 9-11/*"}),
            HTTPError(checkpoint.url, 416, "Range Not Satisfiable", {}, None),
            response(200, content, {}),
        ]
        ranges = ["bytes=3-", "bytes=9-", "bytes=12-", None]
    else:
        class InterruptedResponse(BytesIO):
            def read1(self, size=-1):
                chunk = super().read1(size)
                if not chunk:
                    raise TimeoutError("lengthless response stalled")
                return chunk

        first = InterruptedResponse(content[:3])
        first.status = 200
        first.headers = {}
        responses = [
            first,
            response(206, content[3:6], {"Content-Range": "bytes 3-5/*"}),
            response(206, content[6:9], {"Content-Range": "bytes 6-8/*"}),
            response(206, content[9:], {"Content-Range": "bytes 9-11/*"}),
        ]
        ranges = [None, "bytes=3-", "bytes=6-", "bytes=9-"]
        if outcome == "exhausted":
            responses[-1] = response(206, b"xxx", {"Content-Range": "bytes 9-11/*"})
            responses.append(response(206, b"!", {"Content-Range": "bytes 12-12/*"}))
            ranges.append("bytes=12-")

    network = Mock(side_effect=responses)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    bad = tmp_path / "model.ckpt.bad"
    if outcome == "exhausted":
        with pytest.raises(RuntimeError, match="downloaded file has sha256"):
            checkpoints.fetch(checkpoint.key, tmp_path)
        assert bad.read_bytes() == content[:9] + b"xxx!"
        assert not (tmp_path / checkpoint.filename).exists()
    else:
        assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
        assert not bad.exists()
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == ranges



@pytest.mark.parametrize(
    "failure,known_size",
    [(IncompleteRead(b""), True), (TimeoutError(), True), (None, True), (None, False)],
)
@pytest.mark.parametrize("forced_restart", [False, True])
def test_fetch_keeps_partial_when_replacement_delivers_no_bytes(
    tmp_path, monkeypatch, failure, known_size, forced_restart
):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt",
        size=len(content) if known_size else None,
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(content[:6])

    class EmptyResponse(BytesIO):
        status = 200
        headers = {"Content-Length": str(len(content))} if known_size else {}

        def read1(self, size=-1):
            if failure is not None:
                raise failure
            return b""

    responses = [EmptyResponse()] + [OSError("unavailable")] * (3 if forced_restart else 4)
    if forced_restart:
        responses.insert(0, HTTPError(checkpoint.url, 416, "Range Not Satisfiable", {}, None))
    network = Mock(side_effect=responses)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    with pytest.raises(RuntimeError, match="failed after 5 attempts"):
        checkpoints.fetch(checkpoint.key, tmp_path)

    retry_range = None if forced_restart else "bytes=6-"
    assert part.read_bytes() == content[:6]
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == ["bytes=6-"] + [retry_range] * 4


def test_fetch_accepts_empty_response_with_matching_digest(tmp_path, monkeypatch):
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(b"").hexdigest(), "model.ckpt"
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(b"stale")
    response = BytesIO()
    response.status = 200
    response.headers = {}
    network = Mock(return_value=response)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == b""
    network.assert_called_once()


@pytest.mark.parametrize("forced_restart", [False, True])
@pytest.mark.parametrize("replacement", ["overlong", "complete", "short"])
def test_fetch_replacement_preserves_or_updates_partial(tmp_path, monkeypatch, forced_restart, replacement):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt",
        size=len(content),
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    part = tmp_path / "model.ckpt.part"
    part.write_bytes(content[:6])

    class FullResponse(BytesIO):
        status = 200
        headers = {}

        def read1(self, size=-1):
            return self.read(min(size, 4))

    body = {"overlong": b"x" * 13, "complete": content, "short": content[:8]}[replacement]
    responses = [FullResponse(body)]
    ranges = ["bytes=6-"]
    if forced_restart:
        responses.insert(0, HTTPError(checkpoint.url, 416, "Range Not Satisfiable", {}, None))
        ranges.append(None)
    if replacement == "overlong":
        offset = 0 if forced_restart else 6
        remaining = 5 - len(responses)
        responses.extend(OSError("unavailable") for _ in range(remaining))
        ranges.extend([f"bytes={offset}-" if offset else None] * remaining)
    elif replacement == "short":
        suffix = BytesIO(content[8:])
        suffix.status = 206
        suffix.headers = {"Content-Range": "bytes 8-11/12"}
        responses.append(suffix)
        ranges.append("bytes=8-")

    network = Mock(side_effect=responses)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)
    monkeypatch.setattr(checkpoints.time, "sleep", Mock())

    if replacement == "overlong":
        with pytest.raises(RuntimeError, match="failed after 5 attempts"):
            checkpoints.fetch(checkpoint.key, tmp_path)
        assert part.read_bytes() == content[:6]
    else:
        assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
        assert not part.exists()
    assert [call.args[0].get_header("Range") for call in network.call_args_list] == ranges
    assert {path.name for path in tmp_path.iterdir()} == {
        "model.ckpt.lock", "model.ckpt.part" if replacement == "overlong" else "model.ckpt",
    }



def test_fetch_discards_abandoned_replacement_stage(tmp_path, monkeypatch):
    content = b"prefixsuffix"
    checkpoint = checkpoints.Checkpoint(
        "test", "https://example.invalid/model.ckpt", sha256(content).hexdigest(), "model.ckpt", len(content),
    )
    monkeypatch.setitem(checkpoints.REGISTRY, checkpoint.key, checkpoint)
    (tmp_path / "model.ckpt.part").write_bytes(content[:6])
    abandoned = tmp_path / "model.ckpt.part.replacement"
    abandoned.write_bytes(b"discard these bytes")
    response = BytesIO(content[6:])
    response.status = 206
    response.headers = {"Content-Range": "bytes 6-11/12"}
    network = Mock(return_value=response)
    monkeypatch.setattr(checkpoints.urllib.request, "urlopen", network)

    assert checkpoints.fetch(checkpoint.key, tmp_path).read_bytes() == content
    assert network.call_args.args[0].get_header("Range") == "bytes=6-"
    assert not abandoned.exists()
