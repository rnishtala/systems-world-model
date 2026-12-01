"""Two-round, four-method retrospective study. Run from the repository root."""

import argparse
from dataclasses import dataclass
import io
import tarfile
import os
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
import frozen_suite as suite

DEFAULT_UPSTREAM = Path("artifacts/rcaeval-agent-local/upstream")
PIN = "3c3e25f3f50a511beb777117b63ead4acb8fdf5a"
CANON = [f"re{n}-{s}" for n in (1, 2, 3) for s in ("ob", "ss", "tt")]
DATA = {dataset: suite.DATA.get(dataset, "rcaeval-" + dataset) for dataset in CANON}
DATA.update(
    {
        "porto-ss": "porto-ss",
        "opennet-ss": "opennet-ss",
        "legacy-ss": "rcd-ss",
        "tvdiag-ss": "tv-net-ss",
        "trace-pair-ss": "live-paired-ss",
    }
)
ROUNDS = {"original": "Original", "all": "RE2-average presence"}
UI = "https://noninstructive-unprevalently-minerva.ngrok-free.dev/experiments/#"


@dataclass(frozen=True)
class StudyRun:
    directory: Path
    data_root: Path
    upstream: Path
    conditions: dict[str, str]
    workers: int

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


def rank_with_frozen_dreamer(run, dataset):
    dest = run.directory / dataset / "dreamer.json"
    if dest.exists():
        return suite.read(dest)
    root = run.data_root / DATA[dataset]
    pins = Path(__file__).with_name("pins") / (dataset.split("-")[-1] + ".sha256")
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
    ranks = {
        m: suite.fuse(
            root, [suite.read(folder / f"{m}-{seed}.json") for seed in (42, 43)]
        )
        for m in run.conditions
    }
    save(dest, ranks)
    return ranks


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
                        [dataset, payload, agent.MODEL, agent.PROMPT], sort_keys=True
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
        reply = agent.ask(payload, dataset)
        ranking = json.loads(reply["choices"][0]["message"]["content"])["ranks"]
        if not ranking or not set(ranking) <= set(payload["candidates"]):
            raise ValueError("Invalid Qwen ranks")
        save(
            path,
            dict(
                ranks=list(dict.fromkeys(ranking)),
                model=reply["model"],
                usage=reply["usage"],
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


def score(run, dataset, mode, path, digest, publish):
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
    if not publish:
        return
    publisher = Path("launcher/publish_rcaeval.py").read_text()
    uid = (
        suite.kube(
            "exec -i deploy/swm-experiments -- python -c " + shlex.quote(publisher),
            json.dumps(package).encode(),
        )
        .decode()
        .strip()
    )
    verify = """
import hashlib
import json
import sqlite3
import sys

db = sqlite3.connect('/results/experiments/queue.sqlite')
run_body, report_body = db.execute(
    'SELECT a.body, b.body FROM runs a JOIN rcaeval_reports b ON a.id=b.id WHERE a.id=?',
    (sys.argv[1],),
).fetchone()
assert json.loads(run_body)['status'] == 'completed'
predictions = json.loads(report_body)['predictions']
print(hashlib.sha256(predictions.encode()).hexdigest())
"""

    assert (
        suite.kube(
            "exec deploy/swm-experiments -- python -c "
            + shlex.quote(verify)
            + " "
            + shlex.quote(uid)
        )
        .decode()
        .strip()
        == sha
    )
    save(report_path, dict(package, ui_url=UI + uid))
    print(dataset, mode, UI + uid, flush=True)


def evaluate_cohort(run, dataset, publish):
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
        score(run, dataset, mode, path, hashes[mode], publish)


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
        default=None,
        help="Use local prepared cohort directories instead of retrieving the pinned lab inputs",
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
        "--publish",
        action="store_true",
        help="Also publish a new completed report per condition in the lab UI",
    )
    args = parser.parse_args()
    if "all" in args.dataset and len(args.dataset) > 1:
        parser.error("Use --dataset all by itself")
    datasets = (
        list(DATA) if args.dataset == ["all"] else list(dict.fromkeys(args.dataset))
    )
    local_data = args.data_root.resolve() if args.data_root else None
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
        directory, local_data or directory / "data", upstream, conditions, args.workers
    )
    print("Run directory:", directory, flush=True)
    save(
        directory / "protocol.json",
        dict(
            datasets=datasets,
            conditions=list(conditions.values()),
            baro_revision=PIN,
            model=agent.MODEL,
            qwen_seed=8172,
            dreamer_seeds=[42, 43],
        ),
    )
    for dataset in datasets:
        cohort = run.data_root / DATA[dataset]
        if local_data is None:
            digest = suite.read(Path(__file__).with_name("pins") / "inputs.json")[
                dataset
            ]
            archive = suite.kube(
                f"exec deploy/swm-experiments -- cat /results/paired-study-inputs/v1/{dataset}-{digest}.tar.gz"
            )
            if hashlib.sha256(archive).hexdigest() != digest:
                raise ValueError(f"Study input checksum mismatch for {dataset}")
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
                tar.extractall(cohort, filter="data")
        for path in (cohort / "answers.json", cohort / "blind/manifest.json"):
            if not path.is_file():
                parser.error(f"Missing prepared cohort input: {path}")
        evaluate_cohort(run, dataset, args.publish)


if __name__ == "__main__":
    main()
