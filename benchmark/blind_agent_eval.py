"""Run paired single-turn, metrics-only RE2-OB agents on anonymized held-out arrays."""

import json
import os
import socket
import shlex
import subprocess
import time

import numpy as np
import pandas as pd

MODEL = "qwen36"
PROMPT = (
    "Identify the service where the injected fault originated in this Online Boutique incident. "
    "Compare signals across services; downstream symptoms can be large. The table gives the "
    "metric, pre median, post median, post peak and largest absolute shift in any of five "
    "post-window minute medians relative to the pre median. An optional learned service "
    "ranking is advisory. Return a JSON object with ranks: three distinct candidate services "
    "most likely first. Do not use external tools."
)


def ask(payload, dataset):
    limit = min(3, len(payload["candidates"]))
    system = {"tt": "Train Ticket", "ss": "Sock Shop", "ob": "Online Boutique"}[
        dataset.split("-")[-1]
    ]
    prompt = PROMPT.replace("Online Boutique", system)
    if limit == 2:
        prompt = prompt.replace("three distinct", "two distinct")
    schema = dict(
        type="object",
        required=["ranks"],
        properties=dict(
            ranks=dict(
                type="array",
                minItems=limit,
                maxItems=limit,
                items=dict(type="string", enum=payload["candidates"]),
            )
        ),
    )
    body = json.dumps(
        dict(
            model=MODEL,
            temperature=0,
            seed=8172,
            max_tokens=256,
            chat_template_kwargs={"enable_thinking": False},
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ranking", "schema": schema},
            },
            messages=[
                dict(role="system", content=prompt),
                dict(role="user", content=json.dumps(payload, separators=(",", ":"))),
            ],
        )
    ).encode()
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        os.environ.get("SWM_AMD_SSH", "rajnishtala@amd-halo"),
        'curl -fsS --max-time 180 -H "Content-Type: application/json" --data-binary @- '
        "http://127.0.0.1:8081/v1/chat/completions",
    ]
    if os.getenv("SWM_STUDY_ON_AMD") == "1":
        if socket.gethostname().split(".")[0] != "amd-halo":
            raise RuntimeError("AMD-local transport requires amd-halo")
        command = shlex.split(command[-1])
    for attempt in range(3):
        reply = subprocess.run(command, input=body, capture_output=True)
        if reply.returncode == 0:
            return json.loads(reply.stdout)
        if attempt == 2:
            raise RuntimeError(reply.stderr.decode()[-500:])
        time.sleep(3)


def incident_evidence(blind, cid, baro, dataset):
    a = np.load(blind / (cid + ".npz"))
    df = (
        pd.DataFrame(a["values"], columns=a["columns"])
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0)
    )
    df = df.loc[:, ~df.columns.str.endswith("_latency-50")].rename(
        columns=lambda c: c.replace("_latency-90", "_latency")
    )
    t = a["time"]
    cols = [c for c in df if c not in ("time", "time.1")]
    df = df[cols].copy()
    candidates = sorted({c.split("_")[0] for c in cols})
    pre, post = df[t < 0], df[t >= 0]
    mins = pd.DataFrame(
        [df[(t >= s) & (t < s + 60)].median() for s in range(0, 300, 60)]
    )
    table = pd.concat(
        [pre.median(), post.median(), post.max(), (mins - pre.median()).abs().max()],
        axis=1,
    )
    metrics = [[k, *[float(f"{v:.5g}") for v in vals]] for k, vals in table.iterrows()]
    df["time"] = t
    ranks = baro.baro(df, 0, dataset=dataset)["ranks"]
    services = list(dict.fromkeys(c.split("_")[0] for c in ranks))
    return dict(candidates=candidates, metrics=metrics), services
