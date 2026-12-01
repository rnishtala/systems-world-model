import io
import json

import pytest

from microservice import collect as collector
from microservice import live
from microservice.ledger_probe import RNG


@pytest.mark.parametrize("second_attempt_slow", [True, False])
def test_over_budget_replays_the_same_case_once(monkeypatch, second_attempt_slow):
    case = {"fault": 7, "regime": 1, "repeat": 1}
    rng = RNG(241)
    reference = RNG(241)
    expected = live.validation_controls(7, reference, True)
    calls = []
    clock = [0.0]
    monkeypatch.setattr(collector.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(live, "reset", lambda: calls.append("reset"))
    monkeypatch.setattr(live, "wait_for_idle", lambda: calls.append("drained"))
    monkeypatch.setattr(
        live,
        "request",
        lambda service, path, settings, control: calls.append((service, settings)),
    )

    def warmup(target, n):
        if "drained" not in calls or second_attempt_slow:
            clock[0] += 36
        return n

    monkeypatch.setattr(collector, "batch", warmup)
    monkeypatch.setattr(collector, "frame", lambda target, n: {"target": target})
    audit = io.StringIO()

    def run():
        return collector.collect_case(case, False, 241, 60, "mixed", rng, audit)

    if second_attempt_slow:
        with pytest.raises(collector.IncidentOverBudget):
            run()
    else:
        row = run()
        assert row["episode"] == 60 and len(row["base"]) == 4
    records = [json.loads(line) for line in audit.getvalue().splitlines()]
    assert [r["outcome"] for r in records] == [
        "over_budget",
        "over_budget" if second_attempt_slow else "accepted",
    ]
    assert records[0]["phase_seconds"]["warmup_checkout_1"] == 36
    assert "base_1" not in records[0]["phase_seconds"]
    assert records[0]["controls"] == records[1]["controls"]
    assert records[0]["loads"] == records[1]["loads"] == [10, 4]
    assert calls == [
        "reset",
        *expected,
        "reset",
        "drained",
        "reset",
        *expected,
        "reset",
    ]
    assert rng.r.getstate() == reference.r.getstate()


@pytest.mark.parametrize("failure", ["reset", "drain", "invalid observation"])
def test_safety_failures_stop_collection(monkeypatch, failure):
    def fail():
        raise RuntimeError(failure)

    def measure(*args):
        if failure == "invalid observation":
            fail()
        raise collector.IncidentOverBudget("slow")

    monkeypatch.setattr(collector, "measure_attempt", measure)
    monkeypatch.setattr(live, "reset", fail if failure == "reset" else lambda: None)
    monkeypatch.setattr(live, "wait_for_idle", fail)
    audit = io.StringIO()
    with pytest.raises(RuntimeError, match=failure):
        collector.collect_case(
            {"regime": 0, "fault": 0, "repeat": 0}, False, 1, 0, "mixed", RNG(1), audit
        )
    rows = [json.loads(line) for line in audit.getvalue().splitlines()]
    assert len(rows) == (2 if failure == "drain" else 1)
    assert all(row["outcome"] != "accepted" for row in rows)


def test_drain_waits_for_idle_on_all_services(monkeypatch):
    counts = iter([0, 1, 0, 0, 0, 0])

    def request(service, path):
        if path == "/health":
            return {"ready": True}
        return {"counters": {"active_requests": next(counts)}}

    monkeypatch.setattr(live, "request", request)
    monkeypatch.setattr(live.time, "sleep", lambda seconds: None)
    live.wait_for_idle()
    assert list(counts) == []
