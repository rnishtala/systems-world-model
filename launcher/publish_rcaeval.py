"""Atomically register a scored benchmark and its frozen evidence on the results PVC."""

import hashlib
import json
import os
from pathlib import Path
import re
import sys

from launcher.common import ADMIN
from launcher.store import Store


def publish(store, package):
    key = package["evaluation_id"]
    dataset = package["dataset"]
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", key) or not re.fullmatch(
        r"(?:re[123]-(?:ob|ss|tt)|porto-ss|opennet-ss|legacy-ss|tvdiag-ss|trace-pair-ss)",
        dataset,
    ):
        raise ValueError("Invalid evaluation identity or dataset")
    uid = hashlib.sha256(("rcaeval/" + key).encode()).hexdigest()[:12]
    summary = package["summary"]
    blob = package["predictions"]
    if hashlib.sha256(blob.encode()).hexdigest() != summary["prediction_sha256"]:
        raise ValueError("Frozen prediction digest mismatch")
    evidence = json.loads(blob)
    if (
        len(evidence) != summary["cases"]
        or evidence.keys() != package["answers"].keys()
    ):
        raise ValueError("Incomplete per-case report")
    body = json.dumps(package, sort_keys=True)
    run = dict(
        id=uid,
        mode="rcaeval",
        owner=ADMIN,
        created=package["finished"],
        finished=package["finished"],
        status="completed",
        phase="Scored",
        name="RCAEval · " + dataset.upper(),
        dataset=dataset,
        rcaeval_summary=summary,
    )
    if dataset == "trace-pair-ss":
        run["name"] = "Sock Shop · Paired Front-end and User traces"
    if dataset == "tvdiag-ss":
        run["name"] = "TVDiag Sock Shop · Network delay and packet loss"
    if dataset == "legacy-ss":
        run["name"] = "Legacy Sock Shop · Telemetry override"
    if dataset == "opennet-ss":
        run["name"] = "OpenNetAI Sock Shop · Two-seed agreement"
    if dataset == "porto-ss":
        run["name"] = "FEUP Sock Shop · Calibrated switching test"
    if summary.get("kind") == "paired-study":
        run["name"] = dataset.upper() + " · Four-method study · " + summary["condition"]
    if summary.get("kind") == "presence-replay":
        run["name"] += " · Presence-indicator replay"
    if summary.get("kind") == "frozen-suite":
        run["name"] += " · Frozen Dreamer"
    with store.db:
        store.db.execute(
            "CREATE TABLE IF NOT EXISTS rcaeval_reports (id TEXT PRIMARY KEY, body TEXT NOT NULL)"
        )
        previous = store.db.execute(
            "SELECT body FROM rcaeval_reports WHERE id=?", (uid,)
        ).fetchone()
        if previous:
            saved = json.loads(previous[0])
            if any(saved.get(k) != v for k, v in package.items() if k != "finished"):
                raise ValueError("Evaluation already published with different content")
            return uid
        store.db.execute(
            "INSERT INTO runs VALUES (?,?,?)", (uid, run["created"], json.dumps(run))
        )
        store.db.execute("INSERT INTO rcaeval_reports VALUES (?,?)", (uid, body))
    return uid


if __name__ == "__main__":
    store = Store(
        Path(os.environ.get("RESULTS_ROOT", "/results/experiments")) / "queue.sqlite"
    )
    print(publish(store, json.load(sys.stdin)))
