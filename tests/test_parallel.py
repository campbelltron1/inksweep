"""Process supervision tests independent of CUDA hardware."""
from queue import Queue
from types import SimpleNamespace

import pytest

from inksweep.sweep import SweepConfig, run_parallel


class Process:
    def __init__(self, exitcode, start_error=None):
        self.exitcode = exitcode
        self.start_error = start_error
        self.joined = False
        self.killed = False

    def start(self):
        if self.start_error:
            raise self.start_error

    def is_alive(self):
        return self.exitcode is None

    def kill(self):
        self.killed = True
        self.exitcode = -9

    def join(self):
        assert not self.is_alive()
        self.joined = True


class TestQueue(Queue):
    __test__ = False

    def get(self, block=True, timeout=None):
        if block:
            timeout = 0.01 if timeout is None else min(timeout, 0.01)
        return super().get(block, timeout)

    def close(self):
        pass

    def cancel_join_thread(self):
        pass


class Context:
    def __init__(self, processes, messages):
        self.processes = iter(processes)
        results = TestQueue()
        for message in messages:
            results.put(message)
        self.jobs = TestQueue()
        self.queues = iter((self.jobs, results))

    def Process(self, **kwargs):
        return next(self.processes)

    def Queue(self):
        return next(self.queues)


def run(monkeypatch, processes, messages=()):
    context = Context(processes, messages)
    monkeypatch.setattr("multiprocessing.get_context", lambda method: context)
    return run_parallel(list, {}, "unused", SweepConfig(depths=[0]), {},
                        [f"cuda:{rank}" for rank in range(len(processes))])


@pytest.mark.parametrize("exitcode", [-9, 0])
def test_missing_terminal_message_cleans_up_peer(monkeypatch, exitcode):
    failed, peer = Process(exitcode), Process(None)
    with pytest.raises(RuntimeError, match=rf"gpu0 exited with code {exitcode}"):
        run(monkeypatch, [failed, peer])
    assert failed.joined and peer.joined and peer.killed


def test_parallel_returns_records_in_arrival_order(monkeypatch):
    processes = [Process(0), Process(0)]
    records = [{"depth": 2}, {"depth": 1}]
    assert run(monkeypatch, processes, [
        ("ok", records[0]), ("done", 1), ("ok", records[1]), ("done", 0),
    ]) == records
    assert all(process.joined and not process.killed for process in processes)


def test_reported_worker_exception_keeps_traceback(monkeypatch):
    processes = [Process(0), Process(0)]
    with pytest.raises(RuntimeError, match="gpu1: trace from worker"):
        run(monkeypatch, processes, [("error", (1, "trace from worker")), ("done", 0)])
    assert all(process.joined and not process.killed for process in processes)


def test_partial_worker_start_cleans_up_started_peer(monkeypatch):
    peer = Process(None)
    failed = Process(None, OSError("spawn failed"))
    with pytest.raises(OSError, match="spawn failed"):
        run(monkeypatch, [peer, failed])
    assert peer.joined and peer.killed
    assert not failed.joined and not failed.killed


def test_parallel_waits_for_matching_surfaces(monkeypatch):
    from test_sweep import fake_spec

    context = Context([Process(0), Process(0)], [
        ("surface", (1, "a", (3, 4, 5), 9.0)), ("surface", (0, "a", (3, 4, 5), 9.0)),
        ("done", 0), ("done", 1),
    ])
    monkeypatch.setattr("multiprocessing.get_context", lambda method: context)
    run_parallel(lambda: [fake_spec()], {}, "unused", SweepConfig(depths=[0], orientations=("reverse",)),
                 {}, ["cpu", "cpu"])
    assert context.jobs.get_nowait().reader == "fake"
    assert [context.jobs.get_nowait() for _ in range(2)] == [None, None]


@pytest.mark.parametrize("failure", [("surface", (1, "b", (3, 4, 5), 9.0)), ("error", (1, "load failed"))])
def test_bad_surface_releases_peers_without_jobs(monkeypatch, failure):
    from test_sweep import fake_spec

    messages = [("surface", (0, "a", (3, 4, 5), 9.0)), failure, ("done", 0)]
    if failure[0] == "surface":
        messages.append(("done", 1))
    context = Context([Process(0), Process(0)], messages)
    monkeypatch.setattr("multiprocessing.get_context", lambda method: context)
    reason = "different surface" if failure[0] == "surface" else "load failed"
    with pytest.raises(RuntimeError, match=reason):
        run_parallel(lambda: [fake_spec()], {}, "unused", SweepConfig(depths=[0]), {}, ["cpu", "cpu"])
    assert [context.jobs.get_nowait() for _ in range(2)] == [None, None]
    assert context.jobs.empty()


def test_exit_while_peer_waits_for_surface(monkeypatch):
    failed, peer = Process(-9), Process(None)
    with pytest.raises(RuntimeError, match="gpu0 exited with code -9"):
        run(monkeypatch, [failed, peer], [("surface", (1, "a", (3, 4, 5), 9.0))])
    assert failed.joined and peer.joined and peer.killed


def test_worker_reports_loaded_surface_before_taking_jobs(monkeypatch, tmp_path):
    from inksweep import sweep
    from test_sweep import surface_of, synthetic_volume

    def digest(volume, voxel_um=9.0):
        surface = surface_of(volume)
        surface.voxel_size_um = voxel_um
        monkeypatch.setattr(sweep.iox, "open_surface", lambda: surface)
        results = Queue()

        class Jobs:
            def get(self):
                assert results.qsize() == 1
                return None

        sweep._worker(1, "cpu", {}, str(tmp_path), SweepConfig(depths=[0]), list, {}, Jobs(), results,
                      None, report_surface=True)
        kind, (rank, value, shape, spacing) = results.get_nowait()
        assert (shape, spacing) == (volume.shape, voxel_um)
        assert (kind, rank) == ("surface", 1)
        assert results.get_nowait() == ("done", 1)
        return value

    volume = synthetic_volume()
    original = digest(volume)
    assert original == digest(volume.copy())
    assert original != digest(volume, voxel_um=8.0)
    volume[0, 0, 0] += 1
    assert original != digest(volume)


@pytest.mark.parametrize("change", ["same", "pixels", "shape", "voxel", "lazy"])
def test_parallel_compares_with_parent_without_reading_lazy_layers(monkeypatch, change):
    from inksweep import sweep
    from test_sweep import fake_spec, surface_of, synthetic_volume

    volume = synthetic_volume()
    parent = surface_of(volume)
    digest = sweep.Sweep(parent, "unused", SweepConfig(depths=[0]), device="cpu")._surface_digest
    shape = volume.shape
    if change == "pixels":
        volume[0, 0, 0] += 1
    elif change == "shape":
        parent.layers = volume[:, :-1]
    elif change == "voxel":
        parent.voxel_size_um = 8.0
    elif change == "lazy":
        parent.layers = SimpleNamespace(shape=shape)  # metadata only, no slicing

    context = Context([Process(0), Process(0)], [
        ("surface", (0, digest, shape, 9.0)), ("surface", (1, digest, shape, 9.0)), ("done", 0), ("done", 1),
    ])
    monkeypatch.setattr("multiprocessing.get_context", lambda method: context)

    def dispatch():
        run_parallel(lambda: [fake_spec()], {}, "unused", SweepConfig(depths=[0]), {}, ["cpu", "cpu"],
                     parent_surface=parent)

    if change in ("same", "lazy"):
        dispatch()
        assert context.jobs.get_nowait().reader == "fake"
    else:
        with pytest.raises(RuntimeError, match="different surface"):
            dispatch()
        assert context.jobs.get_nowait() is None
