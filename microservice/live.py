"""Experiment operator and telemetry adapter. The policy never gets controls/labels."""

import json
import time
import urllib.request

SERVICES = ("checkout", "payment", "ledger")


def request(service, path, body=None, control=False):
    port = 9090 if control else 8080
    req = urllib.request.Request(
        f"http://swm-{service}.systems-world-model-lab.svc.cluster.local:{port}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=12) as r:
        return json.load(r)


def reset():
    errors = []
    for s in SERVICES:
        try:
            request(s, "/control", {}, True)
        except Exception as e:
            errors.append(str(e))
    if errors:
        raise RuntimeError("Reset failed: " + "; ".join(errors))


def reset_measurement_window():
    """Exclude completed warm-up batches without changing faults or connections.

    Caller must await every warm-up request before opening this window.
    """
    for service in SERVICES:
        request(service, "/metrics/reset", {}, True)


def wait_ready(timeout=45):
    deadline = time.monotonic() + timeout
    while True:
        try:
            for s in SERVICES:
                request(s, "/health")
            break
        except Exception:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    reset()


def wait_for_idle(timeout=30):
    """After a reset, confirm all services are healthy and have drained requests."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        idle = True
        for service in SERVICES:
            if request(service, "/health").get("ready") is not True:
                raise RuntimeError(f"{service} is not ready for a retry")
            metrics = request(service, "/metrics")
            active = metrics["counters"]["active_requests"]
            if type(active) is not int or active < 0:
                raise RuntimeError(f"Invalid active request count for {service}")
            idle = idle and active == 0
        if idle and time.monotonic() <= deadline:
            return
        time.sleep(0.5)
    raise RuntimeError("Services did not drain before the retry deadline")


def validation_controls(fault, rng, shift=False):
    """Sample once, preserving the published case order and random draws."""
    if fault not in range(8):
        raise ValueError("Unknown experiment fault")
    hold = rng.uniform(0.03, 0.05)
    controls = [("ledger", {"db_hold": hold})]
    if fault in (1, 4, 5, 7):
        cpu = rng.uniform(0.055, 0.075) if shift else rng.uniform(0.025, 0.05)
        controls.append(("payment", {"cpu_seconds": cpu}))
    if fault in (2, 5, 6, 7):
        controls.append(("ledger", {"pool_size": 1, "db_hold": hold}))
    if fault in (3, 4, 6, 7):
        delay = rng.uniform(0.26, 0.34) if shift else rng.uniform(0.12, 0.23)
        config = {"delay_seconds": delay, "db_hold": hold}
        if fault in (6, 7):
            config["pool_size"] = 1
        controls.append(("ledger", config))
    # The original protocol sampled a concurrency value here; loads come from the schedule.
    rng.integers(7 if shift else 4, 10 if shift else 7)
    return controls
