"""Shared incident encoding and Dreamer replay for training and diagnosis."""

import json
import os
import sys

import numpy as np

from benchmark.supervision import TARGET, make_agent

WINDOWS = 20
FAULT_WINDOW = WINDOWS // 2
PARTICLES = 16


def training_labels(path, manifest):
    """Require labels for exactly the training incident IDs."""
    rows = json.loads(path.read_text())
    labels = {row["id"]: row["service"] for row in rows}
    expected = {row["id"] for row in manifest if row["split"] == "train"}
    assert all(row.get("split", "train") == "train" for row in rows)
    assert len(rows) == len(labels) and labels.keys() == expected
    return labels


def service_target(service, services):
    return [float(candidate == service) for candidate in services]


class IncidentSpaces:
    """The observation and action shapes used to build the Dreamer agent."""

    def __init__(self, channels, classes):
        import elements

        self.obs_space = dict(
            vector=elements.Space(np.float32, (2 * channels,)),
            reward=elements.Space(np.float32),
            is_first=elements.Space(bool),
            is_last=elements.Space(bool),
            is_terminal=elements.Space(bool),
        )
        self.obs_space[TARGET] = elements.Space(np.float32, (classes,), 0, 1)
        self.act_space = dict(
            reset=elements.Space(bool), action=elements.Space(np.int32, (), 0, 1)
        )

    def close(self):
        pass


def sequence(path, columns):
    """Encode ten pre-fault and ten post-fault windows as values and presence flags."""
    with np.load(path, allow_pickle=False) as incident:
        times = incident["time"]
        values = incident["values"]
        names = incident["columns"].tolist()
    result = np.zeros((WINDOWS, len(columns) * 2), np.float32)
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
        for window in range(WINDOWS):
            start = -300 + 30 * window
            samples = normalized[(times >= start) & (times < start + 30)]
            samples = samples[np.isfinite(samples)]
            if len(samples):
                result[window, channel] = np.mean(samples)
                result[window, len(columns) + channel] = 1
    return result


def load_checkpoint(root, out):
    """Restore the supervised Dreamer used for the paper."""
    metadata = json.loads((root / "metadata.json").read_text())
    columns = metadata["columns"]
    services = metadata["methods"]["dreamer_state"]["classes"]

    sys.path.insert(0, os.environ["DREAMER_SOURCE"])
    import elements
    from dreamerv3 import main as up

    c = elements.Config.load(elements.Path(root / "train/config.yaml")).update(
        logdir=str(out / "inference")
    )
    up.make_env = lambda config, index, **kw: up.wrap_env(
        IncidentSpaces(len(columns), len(services)), config
    )
    agent = make_agent(c, len(services))
    cp = elements.Checkpoint(elements.Path(root / "checkpoint"))
    cp.agent = agent
    cp.load(keys=["agent"])
    return agent, columns, services


def incident_state(agent, windows, classes):
    """Average 16 posterior particles over the ten post-fault windows."""
    import jax

    carry = agent.init_policy(PARTICLES)
    states = []
    for t, v in enumerate(windows):
        obs = dict(
            vector=np.repeat(v[None], PARTICLES, axis=0),
            reward=np.zeros(PARTICLES, np.float32),
            is_first=np.full(PARTICLES, t == 0),
            is_last=np.full(PARTICLES, t == WINDOWS - 1),
            is_terminal=np.full(PARTICLES, t == WINDOWS - 1),
        )
        obs[TARGET] = np.zeros((PARTICLES, classes), np.float32)
        carry, _, _ = agent.policy(carry, obs, mode="eval")
        with jax.transfer_guard("allow"):
            dyn = agent._stack(carry)[1]
            d = np.asarray(dyn["deter"]).reshape(PARTICLES, -1).mean(0)
            s = np.asarray(dyn["stoch"]).reshape(PARTICLES, -1).mean(0)
        states.append(np.concatenate([d, s]))
    return np.mean(states[FAULT_WINDOW:], axis=0)


def replay_incidents(agent, data, manifest, columns, services, masks=None):
    """Replay every row in manifest order, preserving the policy's sampling sequence."""
    for row in manifest:
        windows = sequence(data / (row["id"] + ".npz"), columns)
        if masks is not None and row["split"] == "test":
            windows[:, len(columns) :] = masks
        yield row, windows, incident_state(agent, windows, len(services))
