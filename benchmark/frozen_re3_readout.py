"""Apply a frozen RE2 checkpoint and readout to anonymous independent incidents."""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
from benchmark.dreamer import sequence


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--training-mask-probe")
    p.add_argument(
        "--mask-scope",
        default="all",
        help="all, disk, other, or disk followed by one or more +SERVICE_error channels",
    )
    p.add_argument(
        "--re2-heldout",
        action="store_true",
        help="Preserve the original RE2 inference order and score only held-out incidents",
    )
    p.add_argument(
        "--training-inputs",
        action="store_true",
        help="Score a manifest containing only RE2 training incidents for calibration",
    )
    p.add_argument("--save-scores", action="store_true")
    a = p.parse_args()
    errors = a.mask_scope.split("+")[1:] if a.mask_scope.startswith("disk+") else []
    if errors and (
        len(set(errors)) != len(errors) or not all(e.endswith("_error") for e in errors)
    ):
        p.error("Expected distinct error channels")
    if not errors and a.mask_scope not in ("all", "disk", "other"):
        p.error("Invalid mask scope")
    if a.mask_scope != "all" and not a.training_mask_probe:
        p.error("--mask-scope requires --training-mask-probe")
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
    elif a.training_inputs:
        assert len(manifest) == 60 and all(r["split"] == "train" for r in manifest)
    else:
        assert all(r["split"] == "test" for r in manifest)
    heldout = (
        manifest if a.training_inputs else [r for r in manifest if r["split"] == "test"]
    )
    meta = json.loads((root / "metadata.json").read_text())
    cols = meta["columns"]
    services = meta["methods"]["dreamer_state"]["classes"]
    supervised = meta.get("diagnosis_supervision", False)
    from benchmark.supervision import TARGET, make_agent

    seq = {r["id"]: sequence(data / (r["id"] + ".npz"), cols) for r in manifest}
    if a.training_mask_probe:
        # The raw ridge probe stores pre-standardization training means for every
        # window and channel, including the binary presence half of the vector.
        with np.load(a.training_mask_probe) as raw:
            masks = raw["mean"].reshape(20, 2 * len(cols))[:, len(cols) :]
        assert np.isfinite(masks).all() and ((0 <= masks) & (masks <= 1)).all()
        disk = np.array([col.endswith("_diskio") for col in cols])
        if a.mask_scope != "all" and not (disk.any() and (~disk).any()):
            raise ValueError("Expected both disk I/O and other metric channels")
        if errors:
            for channel in errors:
                if cols.count(channel) != 1:
                    raise ValueError(
                        f"Expected exactly one error channel named {channel}"
                    )
            selected = disk | np.isin(cols, errors)
        else:
            selected = {
                "disk": disk,
                "other": ~disk,
                "all": np.ones(len(cols), dtype=bool),
            }[a.mask_scope]
        for row in heldout:
            x = seq[row["id"]]
            values = x[:, : len(cols)].tobytes()
            indicators = x[:, len(cols) :]
            untouched = indicators[:, ~selected].tobytes()
            indicators[:, selected] = masks[:, selected]
            assert indicators[:, ~selected].tobytes() == untouched
            assert x[:, : len(cols)].tobytes() == values
    sys.path.insert(0, os.environ["DREAMER_SOURCE"])
    import elements
    import jax
    from dreamerv3 import main as up

    class Shape:
        obs_space = dict(
            vector=elements.Space(np.float32, (len(cols) * 2,)),
            reward=elements.Space(np.float32),
            is_first=elements.Space(bool),
            is_last=elements.Space(bool),
            is_terminal=elements.Space(bool),
        )
        act_space = dict(
            reset=elements.Space(bool), action=elements.Space(np.int32, (), 0, 1)
        )

        def close(self):
            pass

    if supervised:
        Shape.obs_space[TARGET] = elements.Space(np.float32, (len(services),), 0, 1)
    c = elements.Config.load(elements.Path(root / "train/config.yaml")).update(
        logdir=str(out / "inference")
    )
    up.make_env = lambda config, index, **kw: up.wrap_env(Shape(), config)
    agent = make_agent(c, len(services)) if supervised else up.make_agent(c)
    cp = elements.Checkpoint(elements.Path(root / "checkpoint"))
    cp.agent = agent
    cp.load(keys=["agent"])
    features = []
    # Average 16 posterior particles to reduce stochastic-state noise.
    for i, r in enumerate(manifest):
        carry = agent.init_policy(16)
        fs = []
        for t, v in enumerate(seq[r["id"]]):
            obs = dict(
                vector=np.repeat(v[None], 16, axis=0),
                reward=np.zeros(16, np.float32),
                is_first=np.full(16, t == 0),
                is_last=np.full(16, t == 19),
                is_terminal=np.full(16, t == 19),
            )
            if supervised:
                obs[TARGET] = np.zeros((16, len(services)), np.float32)
            carry, _, _ = agent.policy(carry, obs, mode="eval")
            with jax.transfer_guard("allow"):
                dyn = agent._stack(carry)[1]
                d = np.asarray(dyn["deter"]).reshape(16, -1).mean(0)
                s = np.asarray(dyn["stoch"]).reshape(16, -1).mean(0)
            fs.append(np.concatenate([d, s]))
        if a.training_inputs or r["split"] == "test":
            features.append(np.mean(fs[10:], axis=0))
    with np.load(a.probe) as probe:
        scores = (np.asarray(features, dtype=np.float64) - probe["mean"]) / probe[
            "scale"
        ] @ probe["weights"] + probe["bias"]
    assert np.isfinite(scores).all()
    if a.save_scores:
        (out / "scores.json").write_text(
            json.dumps(
                {
                    r["id"]: dict(zip(services, row.tolist(), strict=True))
                    for r, row in zip(heldout, scores, strict=True)
                }
            )
        )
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
