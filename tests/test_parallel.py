"""Process supervision tests independent of CUDA hardware."""
from queue import Queue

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
        self.queues = iter((TestQueue(), results))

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
