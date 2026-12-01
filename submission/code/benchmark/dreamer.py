"""Passive telemetry DreamerV3 experiment. No simulated remediation claims."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


from benchmark.replay import (
    FAULT_WINDOW,
    WINDOWS,
    IncidentSpaces,
    sequence,
    service_target,
    training_labels,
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
    parser.add_argument("--steps", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    root = Path(options.data)
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root / "manifest.json").read_text())
    train = [r for r in manifest if r["split"] == "train"]
    truth = training_labels(Path(options.train_answers), manifest)
    columns = set()
    for r in train:
        with np.load(root / (r["id"] + ".npz"), allow_pickle=False) as d:
            columns.update(d["columns"].tolist())
    columns = sorted(columns)
    services = sorted({c.split("_", 1)[0] for c in columns})
    training = [sequence(root / (r["id"] + ".npz"), columns) for r in train]
    targets = np.array(
        [service_target(truth[r["id"]], services) for r in train],
        np.float32,
    )
    import sys

    from benchmark.supervision import TARGET, audit, make_agent

    sys.path.insert(0, os.environ["DREAMER_SOURCE"])
    import elements
    import embodied
    from dreamerv3 import main as upstream

    class IncidentReplayEnv(IncidentSpaces):
        """Replay one randomly sampled training incident per episode."""

        def __init__(self):
            super().__init__(len(columns), len(services))
            self.rng = np.random.default_rng(options.seed)
            self.done = True

        def step(self, action):
            first = bool(action["reset"]) or self.done
            if first:
                index = self.rng.integers(len(training))
                self.seq = training[index]
                self.target = targets[index]
                self.t = 0
            else:
                self.t += 1
            self.done = self.t == WINDOWS - 1
            obs = dict(
                vector=self.seq[self.t],
                reward=np.float32(0),
                is_first=first,
                is_last=self.done,
                is_terminal=self.done,
            )
            obs[TARGET] = (
                self.target
                if self.t >= FAULT_WINDOW
                else np.zeros(len(services), np.float32)
            )
            return obs

    c = configuration(options.seed, out / "train", options.steps)
    upstream.make_env = lambda config, index, **kw: upstream.wrap_env(
        IncidentReplayEnv(), config
    )
    captured = {}

    def build():
        captured["agent"] = make_agent(c, len(services))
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
    (out / "label-audit.json").write_text(
        json.dumps(audit(agent, 2 * len(columns), len(services)), indent=2)
    )
    meta = dict(
        diagnosis_supervision=True,
        methods={"dreamer_state": {"training_cases": len(train), "classes": services}},
        columns=columns,
        seed=options.seed,
        steps=options.steps,
        seconds=time.monotonic() - start,
        upstream_revision="e01491fad6434b2245a3b8ca201dd7faedcc458c",
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("DREAMER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
