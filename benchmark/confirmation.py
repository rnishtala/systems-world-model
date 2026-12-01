"""Fixed confirmation readout. Receives training labels only; never scores test."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from benchmark.dreamer import fit, sequence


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
    truth = {r["id"]: r for r in json.loads(Path(options.answers).read_text())}
    assert set(truth) == {r["id"] for r in manifest if r["split"] == "train"}
    assert all(r["split"] == "train" for r in truth.values())
    meta = json.loads((root / "metadata.json").read_text())
    cols = meta["columns"]
    services = meta["methods"]["dreamer_state"]["classes"]
    supervised = meta.get("diagnosis_supervision", False)
    from benchmark.supervision import TARGET, make_agent

    seq = {r["id"]: sequence(data / (r["id"] + ".npz"), cols) for r in manifest}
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
    features = {"post_mean_full": [], "raw": []}
    # Average 16 posterior particles to reduce stochastic-state noise.
    for i, r in enumerate(manifest):
        carry = agent.init_policy(16)
        posterior_states = []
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
            posterior_states.append(np.concatenate([d, s]))
        features["post_mean_full"].append(np.mean(posterior_states[10:], axis=0))
        features["raw"].append(seq[r["id"]].reshape(-1))
        if i % 25 == 0:
            print("READOUT", i, flush=True)
    train = np.array([r["split"] == "train" for r in manifest])
    y = np.array(
        [
            [float(truth[r["id"]]["service"] == s) for s in services]
            for r in manifest
            if r["split"] == "train"
        ]
    )
    for name, penalty in (("post_mean_full", 100.0), ("raw", 1.0)):
        x = np.asarray(features[name], dtype=np.float64)
        assert np.isfinite(x).all()
        probe = fit(x[train], y, penalty)
        scores = (x - probe["mean"]) / probe["scale"] @ probe["weights"] + probe["bias"]
        assert np.isfinite(scores).all()
        ranks = np.argsort(-scores, axis=1, kind="stable")
        (out / (name + "-predictions.json")).write_text(
            json.dumps(
                [
                    dict(
                        id=r["id"],
                        split=r["split"],
                        ranks=[services[j] for j in ranks[i]],
                    )
                    for i, r in enumerate(manifest)
                ]
            )
        )
        np.savez_compressed(out / (name + "-probe.npz"), **probe)
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                particles=16,
                training_cases=int(train.sum()),
                test_cases=int((~train).sum()),
                test_labels_loaded=False,
            )
        )
    )


if __name__ == "__main__":
    main()
