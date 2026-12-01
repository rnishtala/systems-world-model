"""Apply a frozen RE2 checkpoint and readout to anonymous independent incidents."""

import argparse
import json
from pathlib import Path
import numpy as np
from benchmark.replay import WINDOWS, load_checkpoint, replay_incidents


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--training-mask-probe")
    p.add_argument(
        "--re2-heldout",
        action="store_true",
        help="Preserve the original RE2 inference order and score only held-out incidents",
    )
    a = p.parse_args()
    root = Path(a.root)
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((data / "manifest.json").read_text())
    if a.re2_heldout:
        assert (
            len(manifest) == 90 and sum(r["split"] == "train" for r in manifest) == 60
        )
        assert sum(r["split"] == "test" for r in manifest) == 30
    else:
        assert all(r["split"] == "test" for r in manifest)
    heldout = [row for row in manifest if row["split"] == "test"]
    agent, cols, services = load_checkpoint(root, out)
    masks = None
    if a.training_mask_probe:
        # The raw ridge probe stores pre-standardization training means for every
        # window and channel, including the binary presence half of the vector.
        with np.load(a.training_mask_probe) as raw:
            masks = raw["mean"].reshape(WINDOWS, 2 * len(cols))[:, len(cols) :]
        assert np.isfinite(masks).all() and ((0 <= masks) & (masks <= 1)).all()
    features = [
        state
        for row, _, state in replay_incidents(
            agent, data, manifest, cols, services, masks
        )
        if row["split"] == "test"
    ]
    with np.load(a.probe) as probe:
        scores = (np.asarray(features, dtype=np.float64) - probe["mean"]) / probe[
            "scale"
        ] @ probe["weights"] + probe["bias"]
    assert np.isfinite(scores).all()
    ranks = np.argsort(-scores, axis=1, kind="stable")
    (out / "ranks.json").write_text(
        json.dumps(
            {
                r["id"]: [services[j] for j in ranking]
                for r, ranking in zip(heldout, ranks, strict=True)
            }
        )
    )


if __name__ == "__main__":
    main()
