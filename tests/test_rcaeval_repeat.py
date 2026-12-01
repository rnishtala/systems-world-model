"""Exercise both repeat conditions through the CLI with deterministic model replies."""

import hashlib
import json
import sys
from pathlib import Path


def test_paired_repeat_seals_blind_predictions_before_scoring(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmark"))
    import paired_study as study

    run_directory = tmp_path / "runs" / "0123456789ab"
    from uuid import UUID

    monkeypatch.setattr(
        study.uuid, "uuid4", lambda: UUID("0123456789ab00000000000000000000")
    )
    ds = "trace-pair-ss"
    cohort = tmp_path / study.DATA[ds]
    labels = cohort / "answers.json"
    services = ["user", "front"]
    cases = {
        cid: {
            "baro": services,
            "evidence": {"candidates": services, "metrics": [index]},
        }
        for index, cid in enumerate(("first", "second"))
    }
    study.save(
        labels,
        [
            {"id": "first", "service": "user"},
            {"id": "second", "service": "user"},
            {"id": "short", "service": "user", "abstention": "short window"},
        ],
    )
    study.save(
        cohort / "blind/manifest.json", [{"id": cid, "split": "test"} for cid in cases]
    )
    monkeypatch.setattr(
        study,
        "run_baro",
        lambda run, dataset: study.save(run.directory / dataset / "inputs.json", cases),
    )
    monkeypatch.setattr(
        study,
        "rank_with_frozen_dreamer",
        lambda run, dataset: {
            "original": {"first": services[::-1], "second": services},
            "all": {"first": services, "second": services[::-1]},
        },
    )
    controls = []

    def ask(payload, dataset):
        assert dataset == ds
        assert set(payload) <= {"metrics", "candidates", "learned_service_ranking"}
        (index,) = payload["metrics"]
        if "learned_service_ranking" in payload:
            ranks = payload["learned_service_ranking"]
        else:
            controls.append(index)
            ranks = services if index == 0 else services[::-1]
        return {
            "choices": [{"message": {"content": json.dumps({"ranks": ranks})}}],
            "model": "fixture",
            "usage": {},
        }

    monkeypatch.setattr(study.agent, "ask", ask)
    read = study.suite.read
    seals = {}

    def read_checked(path):
        if path == labels:
            for mode in ("original", "all"):
                sealed = run_directory / ds / (mode + "-sealed.json")
                digest = hashlib.sha256(sealed.read_bytes()).hexdigest()
                assert seals.setdefault(mode, digest) == digest
        return read(path)

    monkeypatch.setattr(study.suite, "read", read_checked)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "repeat",
            "--dataset",
            ds,
            "--condition",
            "both",
            "--data-root",
            str(tmp_path),
            "--upstream",
            str(tmp_path),
            "--output",
            str(tmp_path / "runs"),
            "--workers",
            "1",
        ],
    )
    study.main()

    assert sorted(controls) == [0, 1]
    predictions = {}
    for mode, fixed, broken in (("original", 1, 1), ("all", 0, 0)):
        report = read((run_directory / "reports") / ds / (mode + ".json"))
        summary = report["summary"]
        assert summary["sealed_sha256"] == seals[mode]
        assert (summary["cases"], summary["scored"]) == (3, 2)
        assert summary["paired"] == {
            "fixed": fixed,
            "broken": broken,
            "both": 1 - broken,
            "neither": 2 - fixed,
        }
        assert {arm: scores["top1"] for arm, scores in summary["scores"].items()} == {
            "alone": 1,
            "assisted": 1,
            "baro": 2,
            "dreamer": 1,
        }
        predictions[mode] = json.loads(report["predictions"])
        assert predictions[mode]["short"] == dict.fromkeys(summary["scores"], [])
    assert predictions["original"].keys() == predictions["all"].keys()
    for cid in predictions["original"]:
        for arm in ("alone", "baro"):
            assert predictions["original"][cid][arm] == predictions["all"][cid][arm]
