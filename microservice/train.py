"""Train upstream Dreamer on measured trajectories, excluding test data."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    train(Path(args.out), args.data, args.seed, args.steps, args.resume)


def prepare_training(output, data, seed, steps, resume):
    # configuration adds the pinned upstream checkout before importing elements.
    from microservice.configuration import configuration
    import elements

    log = output / f"train-{seed}"
    if log.exists() and not resume:
        raise SystemExit("Choose fresh output or explicitly --resume")
    if resume and not (log / "config.yaml").exists():
        raise SystemExit("Resume requires existing configuration")
    log.mkdir(parents=True, exist_ok=resume)
    config = configuration(seed, log, steps)
    identity = dict(
        supervision_windows=[6, 8],
        seed=seed,
        steps=steps,
        compositional=True,
        mechanism_supervision=True,
        calibration_sha256=hashlib.sha256(Path(data).read_bytes()).hexdigest(),
        observation_view="trace-probe-target-v1",
    )
    identity_path = output / f"identity-{seed}.json"
    if resume:
        if (
            not identity_path.exists()
            or json.loads(identity_path.read_text()) != identity
        ):
            raise SystemExit("Resume identity mismatch")
        if elements.Config.load(elements.Path(log / "config.yaml")) != config:
            raise SystemExit("Resume configuration mismatch")
    else:
        identity_path.write_text(json.dumps(identity, indent=2))

    return config, identity


def train(output, data, seed, steps, resume):
    config, identity = prepare_training(output, data, seed, steps, resume)
    from microservice.probe_target import ProbeCoverage, ProbeEnv
    from microservice.supervision import make_agent
    import elements
    import embodied
    from dreamerv3 import main as upstream

    def make_env(config, index, **kwargs):
        env = ProbeEnv(data, config.seed * 1000 + index, True)
        return upstream.wrap_env(env, config)

    upstream.make_env = make_env
    agent = coverage = None

    def build_agent():
        nonlocal agent, coverage
        agent = make_agent(config)
        coverage = ProbeCoverage(agent.policy, seed + 9000, True)
        agent.policy = coverage
        return agent

    run_config = elements.Config(
        **config.run,
        replica=0,
        replicas=1,
        logdir=config.logdir,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        report_length=config.report_length,
        consec_train=config.consec_train,
        consec_report=config.consec_report,
        replay_context=config.replay_context,
    )
    config.save(elements.Path(config.logdir) / "config.yaml")
    start = time.time()
    embodied.run.train(
        build_agent,
        lambda: upstream.make_replay(config, "replay"),
        lambda index: upstream.make_env(config, index),
        lambda replay, mode: upstream.make_stream(config, replay, mode),
        lambda: upstream.make_logger(config),
        run_config,
    )

    checkpoint = elements.Checkpoint(elements.Path(output / f"final-{seed}"))
    checkpoint.agent = agent
    checkpoint.save()
    result = dict(
        supervision_windows=[6, 8],
        resumed=resume,
        timing_scope="Current process only; interrupted training time excluded"
        if resume
        else "Complete training process",
        mechanism_supervision=True,
        auxiliary_loss_weight=1.0,
        action_contract="probe-target-v1",
        observation_version=identity["observation_view"],
        seed=seed,
        steps=steps,
        seconds=time.time() - start,
        calibration_sha256=hashlib.sha256(Path(data).read_bytes()).hexdigest(),
        coverage=coverage.stats,
        scope="Empirical surrogate training; no live test episodes used.",
    )
    (output / f"training-{seed}.json").write_text(json.dumps(result, indent=2))
    print("TRAINING_COMPLETE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
