"""Score frozen RE2 Dreamer checkpoints across the nine standard RCAEval datasets."""

import io
import json
import os
import socket
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np

ROOTS = {
    "ob": "rcaeval-confirm-v1",
    "ss": "rcaeval-re2-ss",
    "tt": "rcaeval-train-ticket",
}
DATA = {
    "re2-ob": "rcaeval-confirm-v1",
    "re2-tt": "rcaeval-train-ticket",
    "re3-ob": "rcaeval-re3-independent",
    "re3-tt": "rcaeval-re3-train-ticket",
}
KUBE = "kubectl --kubeconfig=$HOME/.kube/graphrobin.yaml -n systems-world-model-lab "


def kube(command, body=None):
    readonly = command.startswith(
        ("get ", "logs ", "rollout status ", "exec deploy/swm-experiments -- cat ")
    )
    for attempt in range(8 if readonly else 1):
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            os.environ.get("SWM_AMD_SSH", "rajnishtala@amd-halo"),
            KUBE + command,
        ]
        if os.getenv("SWM_STUDY_ON_AMD") == "1":
            if socket.gethostname().split(".")[0] != "amd-halo":
                raise RuntimeError("AMD-local transport requires amd-halo")
            args = ["sh", "-c", KUBE + command]
        r = subprocess.run(
            args, input=body, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if r.returncode == 0:
            return r.stdout
        if r.returncode != 255 or not readonly or attempt == 7:
            raise RuntimeError(r.stderr.decode()[-1500:])
        time.sleep(min(30, 3 * (attempt + 1)))


def read(p):
    return json.loads(p.read_bytes())


def infer(dataset, data, modes, out):
    checkpoint = "/results/" + ROOTS[dataset[-2:]]
    folder = "/results/rcaeval-frozen-suite-v1/" + dataset
    kube("exec deploy/swm-experiments -- mkdir -p " + folder)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(data / "blind", "blind")
        tar.add("benchmark/frozen_re3_readout.py", "readout.py")
    kube("exec -i deploy/swm-experiments -- tar xzf - -C " + folder, buf.getvalue())
    job = read(Path(__file__).with_name("frozen-job.json"))
    name = "swm-frozen-" + dataset + "-" + str(int(time.time()))
    job["metadata"]["name"] = name
    job["spec"]["ttlSecondsAfterFinished"] = 600
    shell = f"""cd {folder}
export PYTHONPATH=/results/rcaeval-confirm-v1:/results/work/upstream DREAMER_SOURCE=/results/work/upstream
cd {checkpoint}
sha256sum model-*/checkpoint/*/agent.pkl readout-*/post_mean_full-probe.npz readout-*/raw-probe.npz > {folder}/{name}.sha
cd {folder}
for seed in 42 43; do
 for mode in {" ".join(modes)}; do
  dest={name}-$seed-$mode
  extra=""
  if [ "$mode" != original ]; then extra="--training-mask-probe {checkpoint}/readout-$seed/raw-probe.npz --mask-scope $mode"; fi
  /results/venv/bin/python readout.py --root {checkpoint}/model-$seed --probe {checkpoint}/readout-$seed/post_mean_full-probe.npz --data blind --out "$dest" {"--re2-heldout" if dataset.startswith("re2-") else ""} $extra
 done
done
cd {checkpoint}
sha256sum -c {folder}/{name}.sha"""
    job["spec"]["template"]["spec"]["containers"][0]["command"].append(shell)
    kube("create -f -", json.dumps(job).encode())
    print(name, flush=True)
    for _ in range(360):
        status = json.loads(kube("get job " + name + " -o json"))["status"]
        if status.get("failed"):
            raise RuntimeError(kube("logs job/" + name + " --tail=30").decode())
        if status.get("succeeded"):
            break
        time.sleep(5)
    else:
        raise TimeoutError(name)
    out.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        for seed in (42, 43):
            ranks = kube(
                f"exec deploy/swm-experiments -- cat {folder}/{name}-{seed}-{mode}/ranks.json"
            )
            (out / f"{mode}-{seed}.json").write_bytes(ranks)
    hashes = kube(f"exec deploy/swm-experiments -- cat {folder}/{name}.sha")
    pins = out / "models.sha256"
    if pins.exists() and pins.read_bytes() != hashes:
        raise ValueError("Checkpoint drift between conditions")
    pins.write_bytes(hashes)


def fuse(data, ranks):
    ids = {r["id"] for r in read(data / "blind/manifest.json") if r["split"] == "test"}
    assert all(set(seed) == ids for seed in ranks)
    fused = {}
    for cid in sorted(ids):
        with np.load(data / "blind" / (cid + ".npz")) as obs:
            candidates = sorted({str(c).partition("_")[0] for c in obs["columns"]})
        scores = {
            s: sum(1 / (1 + seed[cid].index(s)) for seed in ranks if s in seed[cid])
            for s in candidates
        }
        fused[cid] = sorted(candidates, key=lambda s: (-scores[s], s))
    return fused
