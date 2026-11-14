"""Spare (pre-started) workers and the non-blocking catalog, without spawning a real agy."""

from __future__ import annotations

import itertools
import time

import pytest

from antigravity_plugin import models, worker

_ids = itertools.count(1000)


class StubWorker:
    """Stands in for AgyWorker: no process, same pool-facing attributes."""

    def __init__(self, *, command, model, effort, extra_args=(), session_key=None, conversation_id=None):
        self.id = next(_ids)
        self.command, self.model, self.effort = command, model, effort
        self.extra_args = tuple(extra_args)
        self.session_key, self.conversation_id = session_key, conversation_id
        self.history, self.reply, self.tools_sig = (), None, None
        self.busy = self.spare = self._dead = False
        self.turns = 0
        self.last_used = time.monotonic()
        self.terminated = False

    @property
    def pool_key(self):
        return (self.command, self.extra_args)

    def alive(self):
        return not self.terminated and not self._dead

    def terminate(self, *, background=False, grace=0.0):
        self.terminated = True


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(worker, "AgyWorker", StubWorker)
    monkeypatch.setenv("AGY_PREWARM", "1")
    p = worker.WorkerPool()
    yield p
    p.shutdown()


MSGS = [{"role": "user", "content": "hi"}]


def _checkout(p, session="s1", model="gemini-3.8-flash-medium", effort="medium"):
    return p.checkout(
        command="agy", extra_args=(), model=model, effort=effort, session_key=session, messages=MSGS, tools_sig=None
    )


def _spares(p):
    return [w for w in p.workers() if w.spare]


def test_new_session_claims_matching_spare(pool):
    pool._make_spare(("agy", ()), "gemini-3.8-flash-medium", "medium")
    (spare,) = _spares(pool)
    lease = _checkout(pool)
    assert lease.worker is spare and lease.delta is None and lease.fresh
    assert not spare.spare and spare.session_key == "s1"


def test_spare_for_other_model_or_effort_is_not_used(pool):
    pool._make_spare(("agy", ()), "gemini-3.8-flash-medium", "medium")
    lease = _checkout(pool, effort="high")
    assert lease.worker.spare is False and len(_spares(pool)) == 1
    assert lease.worker is not _spares(pool)[0]


def test_resume_never_uses_a_spare(pool):
    pool._make_spare(("agy", ()), "m", "low")
    w = pool._spawn(("agy", ()), "m", "low", "s9", conversation_id="conv-1")
    assert w.conversation_id == "conv-1" and len(_spares(pool)) == 1


def test_anonymous_requests_skip_spares_for_continuation(pool):
    pool._make_spare(("agy", ()), "m", "low")
    lease = pool.checkout(
        command="agy", extra_args=(), model="m", effort="low", session_key=None, messages=MSGS, tools_sig=None
    )
    # claimed as a fresh worker with the full prompt, never treated as holding a (empty) history
    assert lease.delta is None


def test_one_spare_at_most_and_it_never_evicts_real_workers(pool, monkeypatch):
    monkeypatch.setenv("AGY_MAX_WORKERS", "2")
    pool._make_spare(("agy", ()), "a", "low")
    pool._make_spare(("agy", ()), "b", "low")
    assert [w.model for w in _spares(pool)] == ["b"]
    _checkout(pool, session="s1", model="x", effort="low")  # pool full: 1 spare + 1 real
    pool._make_spare(("agy", ()), "c", "low")  # replaces spare b (still 2 live)
    assert [w.model for w in _spares(pool)] == ["c"]
    _checkout(pool, session="s2", model="y", effort="low")  # evicts the spare first
    assert _spares(pool) == [] and {w.session_key for w in pool.workers()} == {"s1", "s2"}
    pool._make_spare(("agy", ()), "d", "low")  # full of real workers: no spare
    assert _spares(pool) == []


def test_prewarm_disabled(pool, monkeypatch):
    monkeypatch.setenv("AGY_PREWARM", "0")
    pool._make_spare(("agy", ()), "m", "low")
    assert _spares(pool) == []


def test_release_of_fresh_lease_schedules_a_spare(pool, monkeypatch):
    calls = []
    monkeypatch.setattr(pool, "prewarm", lambda **kw: calls.append(kw))
    lease = _checkout(pool)
    pool.release(lease, messages=MSGS, reply=None, tools_sig=None, conversation_id="c1")
    assert calls == [{"command": "agy", "extra_args": (), "model": "gemini-3.8-flash-medium", "effort": "medium"}]
    more = [*MSGS, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "again"}]
    lease = pool.checkout(
        command="agy",
        extra_args=(),
        model="gemini-3.8-flash-medium",
        effort="medium",
        session_key="s1",
        messages=more,
        tools_sig=None,
    )
    assert not lease.fresh and lease.delta  # same session continuing on its worker: no new spare
    pool.release(lease, messages=more, reply=None, tools_sig=None, conversation_id="c1")
    assert len(calls) == 1


def test_dead_spare_is_not_claimed(pool):
    pool._make_spare(("agy", ()), "m", "low")
    _spares(pool)[0]._dead = True
    lease = _checkout(pool, model="m", effort="low")
    assert lease.worker.alive() and not lease.worker._dead


def test_known_model_resolves_without_waiting_for_catalog(monkeypatch):
    monkeypatch.setattr(models, "load_catalog", lambda *a, **k: pytest.fail("blocking catalog load"))
    started = []
    monkeypatch.setattr(models, "load_catalog_async", lambda: started.append(1))
    assert models.resolve_model("gemini-4-hydrogen", "xhigh") == ("gemini-4-hydrogen-xhigh", "xhigh")
    assert started == [1]


def test_unknown_model_still_consults_catalog(monkeypatch):
    monkeypatch.setattr(models, "load_catalog", lambda *a, **k: {"gemini-5-flash": ("low", "high")})
    assert models.resolve_model("gemini-5-flash", "high") == ("gemini-5-flash-high", "high")
