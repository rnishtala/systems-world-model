"""Collect leased faults inside the isolated lab namespace."""

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

from microservice import live
from microservice.ledger_probe import RNG, batch, frame


def training_cases(seed):
    rng = RNG(seed)
    cases = []
    for fault in range(8):
        bands = []
        for _ in range(4):
            v = [0] * 4 + [1] * 4
            rng.r.shuffle(v)
            bands.append(v)
        for rep in range(8):
            cpu = rng.uniform(
                *((0.025, 0.05) if bands[0][rep] == 0 else (0.055, 0.075))
            )
            delay = rng.uniform(*((0.12, 0.23) if bands[1][rep] == 0 else (0.26, 0.34)))
            hold = rng.uniform(
                *((0.025, 0.035) if bands[2][rep] == 0 else (0.045, 0.055))
            )
            cases.append(
                dict(
                    fault=fault,
                    repeat=rep,
                    regime=rep // 4,
                    cpu=cpu,
                    delay=delay,
                    hold=hold,
                    pool=1 + bands[3][rep],
                )
            )
    rng.r.shuffle(cases)
    return cases


def configure_training(c):
    live.reset()
    fault = c["fault"]
    control = dict(db_hold=c["hold"])
    if fault in (2, 5, 6, 7):
        control["pool_size"] = c["pool"]
    if fault in (3, 4, 6, 7):
        control["delay_seconds"] = c["delay"]
    live.request("ledger", "/control", control, True)
    if fault in (1, 4, 5, 7):
        live.request("payment", "/control", dict(cpu_seconds=c["cpu"]), True)


def probe_order(repeat, schedule="mixed"):
    if schedule not in ("mixed", "ledger-first"):
        raise ValueError("Unknown probe schedule")
    return (
        ["ledger", "checkout"]
        if schedule == "ledger-first" or repeat % 4 >= 2
        else ["checkout", "ledger"]
    )


BUDGET_SECONDS = 35


class IncidentOverBudget(RuntimeError):
    """Only a clean measurement that runs out of time is eligible for retry."""


@contextmanager
def timed_phase(name, record, start):
    before = time.monotonic()
    try:
        yield
    finally:
        record["phase_seconds"][name] = time.monotonic() - before
    if time.monotonic() - start > BUDGET_SECONDS:
        raise IncidentOverBudget(
            f"Incident exceeded {BUDGET_SECONDS}-second lease safety budget during {name}"
        )


def measure_attempt(case, training, controls, loads, order, record):
    start = time.monotonic()
    try:
        with timed_phase("setup", record, start):
            if training:
                configure_training(case)
            else:
                live.reset()
                for service, settings in controls:
                    live.request(service, "/control", settings, True)
        for target in ("checkout", "ledger"):
            for index in (1, 2):
                with timed_phase(f"warmup_{target}_{index}", record, start):
                    if batch(target, 9) != 9:
                        raise RuntimeError("Warmup failed")

        windows = {"base": [], **{target: [] for target in order}}
        for group, counts in [
            ("base", loads * 2),
            *((target, loads) for target in order),
        ]:
            target = "checkout" if group == "base" else group
            for index, count in enumerate(counts, start=1):
                with timed_phase(f"{group}_{index}", record, start):
                    windows[group].append(frame(target, count))
        base = windows.pop("base")
        seconds = time.monotonic() - start
        if seconds > BUDGET_SECONDS:
            raise IncidentOverBudget("Incident exceeded lease safety budget")
        return dict(base=base, extra=windows, seconds=seconds, utc=time.time())
    finally:
        record["elapsed_seconds"] = time.monotonic() - start


@contextmanager
def audited_attempt(record, audit):
    """Reset the lab before a row can be accepted or a retry can start."""
    try:
        yield
        record["outcome"] = "accepted"
    except IncidentOverBudget as error:
        record.update(outcome="over_budget", error=str(error))
        raise
    except Exception as error:
        record.update(outcome="failed", error=str(error))
        raise
    finally:
        try:
            live.reset()
        except Exception as error:
            record.update(outcome="reset_failed", reset_error=str(error))
            raise
        finally:
            audit.write(json.dumps(record) + "\n")
            audit.flush()
            if record["outcome"] != "accepted":
                print("PROBE_RANGE_FAILURE", json.dumps(record), flush=True)


def collect_case(case, training, seed, episode, schedule, rng, audit):
    identity = dict(
        seed=seed,
        episode=episode,
        fault=case["fault"],
        regime=case["regime"],
        repeat=case["repeat"],
    )
    loads = [3, 9] if case["regime"] == 0 else [4, 10]
    if case["repeat"] % 2:
        loads.reverse()
    order = probe_order(case["repeat"], schedule)
    controls = (
        None
        if training
        else live.validation_controls(case["fault"], rng, bool(case["regime"]))
    )
    max_attempts = 1 if training else 2
    for attempt in range(1, max_attempts + 1):
        record = dict(
            **identity,
            attempt=attempt,
            schedule=schedule,
            controls=controls,
            loads=loads,
            order=order,
            phase_seconds={},
            outcome="interrupted",
        )
        try:
            with audited_attempt(record, audit):
                if attempt > 1:
                    live.wait_for_idle()
                measurement = measure_attempt(
                    case, training, controls, loads, order, record
                )
            return dict(**identity, order=order, **measurement)
        except IncidentOverBudget:
            if attempt == max_attempts:
                raise


def collect(path, training, seed, schedule="mixed"):
    probe_order(0, schedule)
    rng = RNG(seed)
    if training:
        cases = training_cases(seed)
    else:
        cases = [
            dict(regime=g, fault=f, repeat=r)
            for g in (0, 1)
            for f in range(8)
            for r in range(4)
        ]
        rng.r.shuffle(cases)

    rows = []
    path = Path(path)
    live.wait_ready()
    try:
        with (
            path.open("x") as out,
            path.with_suffix(".attempts.jsonl").open("x") as audit,
        ):
            for episode, case in enumerate(cases):
                row = collect_case(case, training, seed, episode, schedule, rng, audit)
                out.write(json.dumps(row) + "\n")
                out.flush()
                rows.append(row)
                print(
                    "PROBE_RANGE_COLLECT",
                    "train" if training else "test",
                    episode + 1,
                    "/64",
                    flush=True,
                )
    finally:
        live.reset()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "test"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--probe-schedule", choices=["mixed", "ledger-first"], default="mixed"
    )
    a = p.parse_args()
    if os.environ.get("POD_NAMESPACE") != "systems-world-model-lab":
        p.error(
            "Run inside systems-world-model-lab with POD_NAMESPACE from the downward API"
        )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    collect(a.out, a.split == "train", a.seed, a.probe_schedule)


if __name__ == "__main__":
    main()
