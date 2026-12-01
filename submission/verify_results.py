"""Recompute all published scores offline. Run with Python 3 from any directory."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("baro", "alone", "assisted", "dreamer")


def load(path):
    return json.loads(path.read_bytes())


def verify(dataset, directory, condition):
    folder = ROOT / "results" / dataset
    sealed = folder / f"{condition}-sealed.json"
    receipt = load(folder / f"{condition}-receipt.json")
    answers = load(ROOT / "data" / directory / "answers.json")
    cases = [row for row in answers if row.get("split", "test") == "test"]
    ranks = load(sealed)
    assert hashlib.sha256(sealed.read_bytes()).hexdigest() == receipt["sealed_sha256"]
    assert set(ranks) == {r["id"] for r in cases if "abstention" not in r}
    assert (len(cases), len(ranks)) == (receipt["cases"], receipt["scored"])
    scores = {m: {"top1": 0, "top3": 0} for m in METHODS}
    counts = dict(both=0, neither=0, fixed=0, broken=0)
    for case in cases:
        row = ranks.get(case["id"], {})
        service = case["service"]
        for method in METHODS:
            for k in (1, 3):
                scores[method][f"top{k}"] += service in row.get(method, [])[:k]
        alone = row.get("alone", [])[:1] == [service]
        assisted = row.get("assisted", [])[:1] == [service]
        outcome = {(True, True): "both", (False, False): "neither",
                   (False, True): "fixed", (True, False): "broken"}[alone, assisted]
        counts[outcome] += 1
    assert scores == receipt["scores"] and counts == receipt["paired"]
    print(dataset, condition, len(cases), *(scores[m]["top1"] for m in METHODS),
          counts["fixed"], counts["broken"])

    return (len(cases), *(scores[m]["top1"] for m in METHODS), counts["fixed"], counts["broken"])


if __name__ == "__main__":
    datasets = load(ROOT / "datasets.json")
    expected = {f"re{i}-{app}" for i in (1, 2, 3) for app in ("ob", "ss", "tt")}
    assert set(datasets) == expected, "Expected all nine RCAEval datasets"
    totals = {"original": (555, 327, 438, 440, 270, 25, 23),
              "all": (555, 327, 438, 468, 435, 38, 8)}
    print("RCAEval: dataset condition cases BARO Qwen Assisted Dreamer gained lost")
    for condition, expected_counts in totals.items():
        rows = [verify(name, directory, condition) for name, directory in sorted(datasets.items())]
        counts = tuple(map(sum, zip(*rows)))
        assert counts == expected_counts, (condition, counts)
        print("RCAEval total", condition, *counts)
