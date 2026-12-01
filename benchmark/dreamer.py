"""Passive telemetry DreamerV3 experiment. No simulated remediation claims."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def sequence(path, columns):
    """Encode ten pre-fault and ten post-fault windows as values and presence flags."""
    with np.load(path, allow_pickle=False) as incident:
        times = incident["time"]
        values = incident["values"]
        names = incident["columns"].tolist()
    result = np.zeros((20, len(columns) * 2), np.float32)
    for channel, name in enumerate(columns):
        if name not in names:
            continue
        readings = values[:, names.index(name)]
        baseline = readings[(times < 0) & np.isfinite(readings)]
        if len(baseline) < 2:
            continue
        scale = np.percentile(baseline, 75) - np.percentile(baseline, 25)
        if scale < 1e-6:
            scale = max(float(np.std(baseline)), 1.0)
        normalized = np.clip((readings - np.median(baseline)) / scale, -20, 20) / 20
        for window in range(20):
            start = -300 + 30 * window
            samples = normalized[(times >= start) & (times < start + 30)]
            samples = samples[np.isfinite(samples)]
            if len(samples):
                result[window, channel] = np.mean(samples)
                result[window, len(columns) + channel] = 1
    return result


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


def configuration(seed, logdir, steps):
    import elements
    import ruamel.yaml as yaml
    from dreamerv3 import main as upstream

    configs = yaml.YAML(typ="safe").load(
        Path(upstream.__file__).with_name("configs.yaml").read_text()
    )
    c = elements.Config(configs["defaults"]).update(configs["size1m"])
    return c.update(
        dict(
            seed=seed,
            logdir=str(logdir),
            task="triage_queue",
            batch_size=8,
            batch_length=16,
            report_length=16,
            **{
                "jax.platform": "cpu",
                "jax.compute_dtype": "float32",
                "jax.prealloc": False,
                "run.steps": steps,
                "run.envs": 1,
                "run.train_ratio": 16.0,
                "run.log_every": 30,
                "run.report_every": 300,
                "run.save_every": 300,
                "run.debug": True,
                "run.usage.nvsmi": False,
                "replay.size": 10000,
                "logger.outputs": ["jsonl"],
                "agent.report": False,
            },
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--train-answers", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--diagnosis-supervision", action="store_true")
    options = parser.parse_args()
    root = Path(options.data)
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root / "manifest.json").read_text())
    train = [r for r in manifest if r["split"] == "train"]
    if options.validation_only:
        assert all(r["split"] in ("train", "validation") for r in manifest), (
            "Test cases prohibited"
        )
    truth = {
        r["id"]: r["service"]
        for r in json.loads(Path(options.train_answers).read_text())
    }
    assert set(truth) == {r["id"] for r in train}, (
        "Training labels must exclude held-out cases"
    )
    columns = set()
    for r in train:
        with np.load(root / (r["id"] + ".npz"), allow_pickle=False) as d:
            columns.update(d["columns"].tolist())
    columns = sorted(columns)
    services = sorted({c.split("_", 1)[0] for c in columns})
    sequences = {
        r["id"]: sequence(root / (r["id"] + ".npz"), columns) for r in manifest
    }
    training = [sequences[r["id"]] for r in train]
    targets = np.array(
        [[float(truth[r["id"]] == service) for service in services] for r in train],
        np.float32,
    )
    import sys

    from benchmark.supervision import TARGET, audit, make_agent

    sys.path.insert(0, os.environ["DREAMER_SOURCE"])
    import elements
    import embodied
    import jax
    from dreamerv3 import main as upstream

    class IncidentReplayEnv:
        """Replay one randomly sampled training incident per episode."""

        def __init__(self):
            self.rng = np.random.default_rng(options.seed)
            self.done = True

        @property
        def obs_space(self):
            space = dict(
                vector=elements.Space(np.float32, (2 * len(columns),)),
                reward=elements.Space(np.float32),
                is_first=elements.Space(bool),
                is_last=elements.Space(bool),
                is_terminal=elements.Space(bool),
            )
            if options.diagnosis_supervision:
                space[TARGET] = elements.Space(np.float32, (len(services),), 0, 1)
            return space

        @property
        def act_space(self):
            return dict(
                reset=elements.Space(bool), action=elements.Space(np.int32, (), 0, 1)
            )

        def step(self, action):
            first = bool(action["reset"]) or self.done
            if first:
                index = self.rng.integers(len(training))
                self.seq = training[index]
                self.target = targets[index]
                self.t = 0
            else:
                self.t += 1
            self.done = self.t == 19
            obs = dict(
                vector=self.seq[self.t],
                reward=np.float32(0),
                is_first=first,
                is_last=self.done,
                is_terminal=self.done,
            )
            if options.diagnosis_supervision:
                obs[TARGET] = (
                    self.target if self.t >= 10 else np.zeros(len(services), np.float32)
                )
            return obs

        def close(self):
            pass

    c = configuration(options.seed, out / "train", options.steps)
    upstream.make_env = lambda config, index, **kw: upstream.wrap_env(
        IncidentReplayEnv(), config
    )
    captured = {}

    def build():
        captured["agent"] = (
            make_agent(c, len(services))
            if options.diagnosis_supervision
            else upstream.make_agent(c)
        )
        return captured["agent"]

    args = elements.Config(
        **c.run,
        replica=0,
        replicas=1,
        logdir=c.logdir,
        batch_size=c.batch_size,
        batch_length=c.batch_length,
        report_length=c.report_length,
        consec_train=c.consec_train,
        consec_report=c.consec_report,
        replay_context=c.replay_context,
    )
    Path(c.logdir).mkdir(parents=True)
    c.save(elements.Path(c.logdir) / "config.yaml")
    start = time.monotonic()
    embodied.run.train(
        build,
        lambda: upstream.make_replay(c, "replay"),
        lambda index: upstream.make_env(c, index),
        lambda replay, mode: upstream.make_stream(c, replay, mode),
        lambda: upstream.make_logger(c),
        args,
    )
    agent = captured["agent"]
    cp = elements.Checkpoint(elements.Path(out / "checkpoint"))
    cp.agent = agent
    cp.save()
    if options.diagnosis_supervision:
        (out / "label-audit.json").write_text(
            json.dumps(audit(agent, 2 * len(columns), len(services)), indent=2)
        )
    print("TRAINED", time.monotonic() - start, flush=True)
    features = {}
    # Reset state per incident; zero rewards and a single no-op action throughout.
    for i, r in enumerate(manifest):
        carry = agent.init_policy(1)
        for t, v in enumerate(sequences[r["id"]]):
            obs = dict(
                vector=v[None],
                reward=np.zeros(1, np.float32),
                is_first=np.array([t == 0]),
                is_last=np.array([t == 19]),
                is_terminal=np.array([t == 19]),
            )
            if options.diagnosis_supervision:
                obs[TARGET] = np.zeros((1, len(services)), np.float32)
            carry, _, _ = agent.policy(carry, obs, mode="eval")
        with jax.transfer_guard("allow"):
            dyn = agent._stack(carry)[1]
            features[r["id"]] = np.concatenate(
                [np.asarray(dyn[k]).reshape(-1) for k in ("deter", "stoch")]
            ).astype(np.float64)
        if i % 25 == 0:
            print("EXTRACT", i, flush=True)
    y = np.array([[float(truth[r["id"]] == s) for s in services] for r in train])
    methods = {}
    for name, values in (
        ("dreamer_state", features),
        (
            "raw_sequence",
            {k: v.reshape(-1).astype(np.float64) for k, v in sequences.items()},
        ),
    ):
        assert all(np.isfinite(v).all() for v in values.values()), "Nonfinite features"
        probe = fit(np.array([values[r["id"]] for r in train]), y)
        np.savez_compressed(out / (name + "-probe.npz"), **probe)
        predictions = []
        for r in manifest:
            scores = (values[r["id"]] - probe["mean"]) / probe["scale"] @ probe[
                "weights"
            ] + probe["bias"]
            assert np.isfinite(scores).all(), "Nonfinite scores"
            predictions.append(
                dict(
                    id=r["id"],
                    ranks=[services[j] for j in np.argsort(-scores, kind="stable")],
                )
            )
        (out / (name + "-predictions.json")).write_text(
            json.dumps(predictions, indent=2)
        )
        methods[name] = dict(training_cases=len(train), classes=services)
    meta = dict(
        diagnosis_supervision=options.diagnosis_supervision,
        auxiliary_weight=1.0 if options.diagnosis_supervision else 0.0,
        methods=methods,
        steps=options.steps,
        seconds=time.monotonic() - start,
        seed=options.seed,
        columns=columns,
        upstream_revision="e01491fad6434b2245a3b8ca201dd7faedcc458c",
        scope="Passive sequence reconstruction; no learned intervention policy; single-seed pilot; ridge penalty 1 frozen before held-out scoring",
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("DREAMER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
