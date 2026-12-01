"""Immutable per-run process: train, freeze, collect fresh test, evaluate."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from launcher.common import dataset_check, NAMESPACE


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--test-seed", type=int, required=True)
    parser.add_argument("--dataset-sha256")
    return parser.parse_args()


def main():
    args = parse_args()
    if os.environ.get("POD_NAMESPACE") != NAMESPACE:
        raise RuntimeError("Wrong namespace")
    if not re.fullmatch("[a-f0-9]{12}", args.run):
        raise ValueError("Invalid run ID")
    root = Path("/results/experiments/runs") / args.run
    root.mkdir(parents=True, exist_ok=True)
    if (root / "models").exists():
        raise RuntimeError("Refusing to overwrite an existing training attempt")
    data = dataset_check(args.dataset, args.dataset_sha256)
    child = None

    def stop(signum, frame):
        if child is not None and child.poll() is None:
            child.terminate()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def run_phase(name, module, *commands, **options):
        nonlocal child
        (root / "progress.json").write_text(
            json.dumps(dict(phase=name, utc=time.time()))
        )
        print("EXPERIMENT_PHASE", name, flush=True)
        command = [sys.executable, "-m", module, *commands]
        for option, value in options.items():
            command.extend(["--" + option.replace("_", "-"), str(value)])
        with (root / "run.log").open("ab", buffering=0) as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            code = child.wait()
        if code:
            raise RuntimeError(f"{name} exited with status {code}")

    models = root / "models"
    readouts = root / "readouts"
    test_data = root / "test.jsonl"
    try:
        run_phase(
            "training",
            "microservice.train",
            data=data,
            out=models,
            seed=args.seed,
            steps=args.steps,
        )
        run_phase(
            "fitting readouts",
            "microservice.validate",
            "fit",
            data=data,
            models=models,
            seed=args.seed,
            out=readouts,
        )
        run_phase(
            "collecting validation incidents",
            "microservice.collect",
            split="test",
            seed=args.test_seed,
            out=test_data,
            probe_schedule="mixed",
        )
        run_phase(
            "evaluating",
            "microservice.validate",
            "evaluate",
            data=test_data,
            models=models,
            seed=args.seed,
            readouts=readouts,
            out=root / "evaluation",
        )
        (root / "progress.json").write_text(
            json.dumps(dict(phase="completed", utc=time.time()))
        )
    finally:
        from microservice.live import reset

        reset()


if __name__ == "__main__":
    main()
