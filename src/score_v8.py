"""Cycling scoring and locked evaluation. Use with scikit-learn 1.10.0."""

import sys
import csv
import json
import joblib
import numpy as np
from train_v8 import split_data, metrics, raw, RESULTS
from score_v7 import calibrate_score
from compare import load


def fuse(local, calibrated):
    x = 11.25 + 1.2 * ((local + calibrated) / 2 - 11.25)
    return np.where(calibrated == 0, 0, np.clip(np.round(x * 2) / 2, 0, 20))


def prepare(rows):
    with open("data/test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "prompt", "essay", "overall_score"])
        for r in rows:
            w.writerow([r["sample_id"], r["prompt"], r["essay"], r["gold"]])


def evaluate(rows, folder, name):
    model = joblib.load("data/v8.joblib")
    local = raw(model, rows)
    scores = {"local": local}
    if folder:
        meta, gold, base = load(folder)
        if gold != {i["sample_id"]: i["gold"] for i in rows}:
            raise ValueError("Sample mismatch")
        ref = json.loads((RESULTS.parent / "configs/settings.json").read_text())
        for k in ("system_prompt_sha256", "request_options"):
            if meta[k] != ref[k]:
                raise ValueError("Unexpected settings")
        v7 = np.array([calibrate_score(i["essay"], base[i["sample_id"]]) for i in rows])
        scores.update(v7=v7, v8=fuse(local, v7))
    out = RESULTS / "v8" / name
    out.mkdir(exist_ok=True, parents=True)
    report = {k: metrics(rows, v) for k, v in scores.items()}
    print(report)
    for lo, hi in [(0, 8), (8, 12), (12, 15), (15, 21)]:
        ix = [j for j, r in enumerate(rows) if lo <= r["gold"] < hi]
        report[f"{lo}-{hi}"] = {
            k: metrics([rows[j] for j in ix], v[ix]) for k, v in scores.items()
        }
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "gold", *scores])
        for r, values in zip(rows, zip(*scores.values())):
            w.writerow(
                [
                    r["sample_id"],
                    r["gold"],
                    *np.clip(np.round(np.array(values) * 2) / 2, 0, 20),
                ]
            )


if __name__ == "__main__":
    _, test = split_data()
    mode = sys.argv[1]
    if mode == "prepare":
        prepare(test)

    elif mode == "local":
        evaluate(test, None, "local")
    elif mode == "test":
        evaluate(test[: int(sys.argv[2])], RESULTS / "baseline/test", "test")
