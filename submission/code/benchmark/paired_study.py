"""Two-round, four-method retrospective study. Run from the repository root."""

import argparse
from dataclasses import dataclass
import os
from urllib.parse import urlsplit
import uuid
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import shlex
import subprocess
import sys
import time

import blind_agent_eval as agent
import run_frozen_job as suite

DEFAULT_UPSTREAM = Path("artifacts/rcaeval-agent-local/upstream")
PIN = "3c3e25f3f50a511beb777117b63ead4acb8fdf5a"
CANON = [f"re{n}-{s}" for n in (1, 2, 3) for s in ("ob", "ss", "tt")]
DATA = {dataset: suite.DATA.get(dataset, "rcaeval-" + dataset) for dataset in CANON}
ROUNDS = {"original": "Original", "all": "RE2-average presence"}


@dataclass(frozen=True)
class StudyRun:
    directory: Path
    data_root: Path
    upstream: Path
    conditions: dict[str, str]
    workers: int
    model_url: str
    model: str
    dreamer_python: Path | None = None

    @property
    def id(self):
        return self.directory.name


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def run_baro(run, dataset):
    if (
        subprocess.check_output(
            ["git", "-C", str(run.upstream), "rev-parse", "HEAD"], text=True
        ).strip()
        != PIN
    ):
        raise ValueError("Unexpected BARO revision")
    sys.path.insert(0, str(run.upstream.resolve()))
    spec = importlib.util.spec_from_file_location(
        "upstream_baro", run.upstream / "RCAEval/e2e/baro.py"
    )
    baro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baro)
    root = run.data_root / DATA[dataset] / "blind"
    manifest = suite.read(root / "manifest.json")
    ids = [r["id"] for r in manifest if r["split"] == "test"]
    cases = {}
    for incident_id in ids:
        evidence, ranking = agent.incident_evidence(root, incident_id, baro, dataset)
        cases[incident_id] = dict(evidence=evidence, baro=ranking)
    save(run.directory / dataset / "inputs.json", cases)
    print(dataset, len(cases), "BARO runs complete", flush=True)


def local_rankings(run, dataset, root, pins):
    code = Path(__file__).resolve().parents[1]
    checkpoint = code.parent / "frozen-models" / suite.ROOTS[dataset[-2:]]
    for line in pins.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        with (checkpoint / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen artifact mismatch: {filename}")

    ranks = {mode: [] for mode in run.conditions}
    for seed in (42, 43):
        probes = checkpoint / f"readout-{seed}"
        for mode in run.conditions:
            output = run.directory / dataset / f"{mode}-{seed}"
            command = [
                str(run.dreamer_python),
                "-m",
                "benchmark.rank_incidents",
                "--data",
                str(root / "blind"),
                "--root",
                str(checkpoint / f"model-{seed}"),
                "--probe",
                str(probes / "post_mean_full-probe.npz"),
                "--out",
                str(output),
            ]
            if dataset.startswith("re2-"):
                command.append("--re2-heldout")
            if mode != "original":
                command.extend(["--training-mask-probe", str(probes / "raw-probe.npz")])
            subprocess.run(command, cwd=code, check=True)
            ranks[mode].append(suite.read(output / "ranks.json"))
    return {mode: suite.fuse(root, seeds) for mode, seeds in ranks.items()}


def rank_with_frozen_dreamer(run, dataset):
    dest = run.directory / dataset / "dreamer.json"
    if dest.exists():
        return suite.read(dest)
    root = run.data_root / DATA[dataset]
    pins = Path(__file__).with_name("pins") / (dataset.split("-")[-1] + ".sha256")
    if run.dreamer_python:
        ranks = local_rankings(run, dataset, root, pins)
    else:
        ranks = cluster_rankings(run, dataset, root, pins)
    save(dest, ranks)
    return ranks


def cluster_rankings(run, dataset, root, pins):
    jobds = dataset + "-" + run.id + "-" + dataset[-2:]
    folder = run.directory / "models" / jobds
    suite.kube(
        "exec deploy/swm-experiments -- python -c "
        + shlex.quote(
            "from launcher.store import Store; from launcher.common import TERMINAL; assert all(r['status'] in TERMINAL for r in Store('/results/experiments/queue.sqlite').all())"
        )
    )
    suite.kube("scale deploy/swm-inference --current-replicas=1 --replicas=0")
    try:
        suite.infer(jobds, root, list(run.conditions), folder)
    finally:
        suite.kube("scale deploy/swm-inference --current-replicas=0 --replicas=1")
        suite.kube("rollout status deploy/swm-inference --timeout=180s")
    if pins.read_bytes() != (folder / "models.sha256").read_bytes():
        raise ValueError(f"Frozen checkpoint mismatch for {dataset}")
    return {
        m: suite.fuse(
            root, [suite.read(folder / f"{m}-{seed}.json") for seed in (42, 43)]
        )
        for m in run.conditions
    }


def query_qwen(run, dataset, cases, ranks):
    # One new response per distinct input in this study. Share identical inputs
    # across rounds, keeping the unassisted control fixed.
    jobs = {}
    lookup = {}
    for incident_id, case in cases.items():
        for mode in run.conditions:
            for arm in ("alone", "assisted"):
                payload = dict(case["evidence"])
                if arm == "assisted":
                    payload["learned_service_ranking"] = ranks[mode][incident_id][:5]
                key = hashlib.sha256(
                    json.dumps(
                        [dataset, payload, run.model_url, run.model, agent.PROMPT],
                        sort_keys=True,
                    ).encode()
                ).hexdigest()
                lookup[incident_id, mode, arm] = key
                jobs[key] = payload
    # Adjacent requests share the full metric prefix, letting the AMD server
    # reuse its KV cache. Every completion is still a fresh, single-turn chat.
    rng = random.Random(8172)
    order = list(cases)
    rng.shuffle(order)
    tasks = []
    assigned = set()
    for incident_id in order:
        keys = list(
            dict.fromkeys(
                lookup[incident_id, m, a]
                for m in run.conditions
                for a in ("alone", "assisted")
            )
        )
        rng.shuffle(keys)
        group = [key for key in keys if key not in assigned]
        assigned.update(group)
        if group:
            tasks.append(group)

    def query_one(key):
        path = run.directory / dataset / "qwen" / f"{key}.json"
        if path.exists():
            return
        payload = jobs[key]
        reply = agent.ask(payload, dataset, run.model_url, run.model)
        ranking = json.loads(reply["choices"][0]["message"]["content"])["ranks"]
        if not ranking or not set(ranking) <= set(payload["candidates"]):
            raise ValueError("Invalid Qwen ranks")
        save(
            path,
            dict(
                ranks=list(dict.fromkeys(ranking)),
                model=reply["model"],
                usage=reply.get("usage"),
            ),
        )

    def run_case(group):
        for key in group:
            query_one(key)

    with ThreadPoolExecutor(max_workers=run.workers) as pool:
        for _ in pool.map(run_case, tasks):
            pass
    return {
        mode: {
            incident_id: dict(
                baro=case["baro"],
                dreamer=ranks[mode][incident_id],
                **{
                    arm: suite.read(
                        run.directory
                        / dataset
                        / "qwen"
                        / (lookup[incident_id, mode, arm] + ".json")
                    )["ranks"]
                    for arm in ("alone", "assisted")
                },
            )
            for incident_id, case in cases.items()
        }
        for mode in run.conditions
    }


def score(run, dataset, mode, path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    answers = suite.read(run.data_root / DATA[dataset] / "answers.json")
    labels = {
        r["id"]: r["service"] for r in answers if r.get("split", "test") == "test"
    }
    omitted = {
        r["id"]
        for r in answers
        if r.get("split", "test") == "test" and "abstention" in r
    }
    evidence = suite.read(path)
    assert set(evidence) == labels.keys() - omitted
    methods = ("baro", "alone", "assisted", "dreamer")
    for incident_id in omitted:
        evidence[incident_id] = {m: [] for m in methods}
    scores = {
        m: {
            "top" + str(k): sum(labels[c] in v[m][:k] for c, v in evidence.items())
            for k in (1, 3)
        }
        for m in methods
    }
    paired = dict(fixed=0, broken=0, both=0, neither=0)
    for incident_id, v in evidence.items():
        unassisted_correct = v["alone"][:1] == [labels[incident_id]]
        assisted_correct = v["assisted"][:1] == [labels[incident_id]]
        if unassisted_correct:
            outcome = "both" if assisted_correct else "broken"
        else:
            outcome = "fixed" if assisted_correct else "neither"
        paired[outcome] += 1
    blob = json.dumps(evidence, sort_keys=True)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    summary = dict(
        kind="paired-study",
        condition=run.conditions[mode],
        cases=len(labels),
        scored=len(labels) - len(omitted),
        scores=scores,
        paired=paired,
        prediction_sha256=sha,
        sealed_sha256=digest,
    )
    package = dict(
        dataset=dataset,
        evaluation_id=f"repeat-{run.id}-{dataset}-{mode}-{sha[:24]}",
        answers=labels,
        predictions=blob,
        summary=summary,
        finished=time.time(),
    )
    report_path = (run.directory / "reports") / dataset / (mode + ".json")
    save(report_path, package)
    print(dataset, run.conditions[mode], scores, report_path, flush=True)


def evaluate_cohort(run, dataset):
    """Seal every condition before reading any scoring labels."""
    run_baro(run, dataset)
    ranks = rank_with_frozen_dreamer(run, dataset)
    predictions = query_qwen(
        run, dataset, suite.read(run.directory / dataset / "inputs.json"), ranks
    )
    paths = {
        mode: run.directory / dataset / (mode + "-sealed.json")
        for mode in run.conditions
    }
    for mode, path in paths.items():
        save(path, predictions[mode])
    hashes = {
        mode: hashlib.sha256(path.read_bytes()).hexdigest()
        for mode, path in paths.items()
    }
    for mode, path in paths.items():
        score(run, dataset, mode, path, hashes[mode])


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Repeat the published four-method diagnosis experiment."
    )
    parser.add_argument("--dataset", nargs="+", choices=[*DATA, "all"], required=True)
    parser.add_argument(
        "--condition", choices=("original", "enhanced", "both"), default="both"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=root.parent / "data",
        help="Directory containing the nine prepared RCAEval datasets",
    )
    parser.add_argument(
        "--upstream",
        type=Path,
        default=root / DEFAULT_UPSTREAM,
        help="Pinned RCAEval checkout (cloned if missing)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "artifacts/repeats",
        help="Parent for fresh run directories",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument(
        "--model-url",
        default=os.getenv("SWM_MODEL_URL"),
        help="Full OpenAI-compatible chat completions URL (or set SWM_MODEL_URL)",
    )
    parser.add_argument("--model", default=os.getenv("SWM_MODEL", agent.MODEL))
    parser.add_argument(
        "--dreamer-python",
        type=Path,
        help="Run the bundled checkpoints locally with this CPU Dreamer interpreter",
    )
    args = parser.parse_args()
    if args.dreamer_python:
        args.dreamer_python = args.dreamer_python.absolute()
        if not args.dreamer_python.is_file():
            parser.error("Dreamer interpreter does not exist")
        source = os.environ.get("DREAMER_SOURCE")
        if not source or not (Path(source) / "dreamerv3").is_dir():
            parser.error("Set DREAMER_SOURCE to the pinned DreamerV3 checkout")
        os.environ["DREAMER_SOURCE"] = str(Path(source).resolve())
    endpoint = urlsplit(args.model_url or "")
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
        parser.error(
            "Provide an HTTP(S) chat completions endpoint via --model-url or SWM_MODEL_URL"
        )
    if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
        parser.error("Use a plain endpoint URL and SWM_MODEL_API_KEY for credentials")
    if "all" in args.dataset and len(args.dataset) > 1:
        parser.error("Use --dataset all by itself")
    datasets = CANON if args.dataset == ["all"] else list(dict.fromkeys(args.dataset))
    local_data = args.data_root.resolve()
    upstream, output = args.upstream.resolve(), args.output.resolve()
    os.chdir(root)
    if not upstream.exists():
        upstream.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "https://github.com/phamquiluan/RCAEval.git",
                str(upstream),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(upstream), "checkout", "--detach", PIN], check=True
        )
    conditions = ROUNDS
    if args.condition != "both":
        mode = "all" if args.condition == "enhanced" else "original"
        conditions = {mode: ROUNDS[mode]}
    directory = output / uuid.uuid4().hex[:12]
    directory.mkdir(parents=True, exist_ok=False)
    run = StudyRun(
        directory,
        local_data,
        upstream,
        conditions,
        args.workers,
        args.model_url,
        args.model,
        args.dreamer_python,
    )
    print("Run directory:", directory, flush=True)
    save(
        directory / "protocol.json",
        dict(
            datasets=datasets,
            conditions=list(conditions.values()),
            baro_revision=PIN,
            model=run.model,
            model_url=run.model_url,
            qwen_seed=8172,
            dreamer_seeds=[42, 43],
            dreamer_execution="local" if run.dreamer_python else "kubernetes",
        ),
    )
    for dataset in datasets:
        cohort = run.data_root / DATA[dataset]
        for path in (cohort / "answers.json", cohort / "blind/manifest.json"):
            if not path.is_file():
                parser.error(f"Missing prepared cohort input: {path}")
        evaluate_cohort(run, dataset)


if __name__ == "__main__":
    main()
