"""Fixed confirmation readout. Receives training labels only; never scores test."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmark.replay import (
    PARTICLES,
    load_checkpoint,
    replay_incidents,
    service_target,
    training_labels,
)


def fit(x, y, penalty=1.0):
    """Fit a standardized ridge classifier with one score per service."""
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-6] = 1
    z = (x - mean) / scale
    bias = y.mean(0)
    return dict(
        mean=mean,
        scale=scale,
        weights=z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)) * penalty, y - bias),
        bias=bias,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    start = time.monotonic()
    root = Path(options.root)
    data = Path(options.data)
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((data / "manifest.json").read_text())
    assert all(r["split"] in ("train", "test") for r in manifest)
    truth = training_labels(Path(options.answers), manifest)
    agent, cols, services = load_checkpoint(root, out)
    states, raw_windows, targets = [], [], []
    for row, windows, state in replay_incidents(agent, data, manifest, cols, services):
        if row["split"] == "train":
            states.append(state)
            raw_windows.append(windows.ravel())
            targets.append(service_target(truth[row["id"]], services))

    states = np.asarray(states, dtype=np.float64)
    assert np.isfinite(states).all()
    classifier = fit(states, np.asarray(targets), penalty=100.0)
    assert all(np.isfinite(value).all() for value in classifier.values())
    np.savez_compressed(out / "post_mean_full-probe.npz", **classifier)
    # The enhanced condition needs just the training means from the raw readings.
    np.savez_compressed(
        out / "raw-probe.npz", mean=np.mean(raw_windows, axis=0, dtype=np.float64)
    )
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                particles=PARTICLES,
                training_cases=len(states),
                test_cases=len(manifest) - len(states),
                test_labels_loaded=False,
            )
        )
    )


if __name__ == "__main__":
    main()
