"""Essay bootstrap for the two held-out sets. No API calls."""

import csv
import json
from pathlib import Path
import numpy as np
from compare import load
from evaluate import summarize

rng = np.random.default_rng(20261213)


def qwk(g, p):
    return 1 - ((g - p) ** 2).mean(axis=-1) / (
        g.var(axis=-1) + p.var(axis=-1) + (g - p).mean(axis=-1) ** 2
    )


def interval(values):
    return np.quantile(values, [0.025, 0.975]).round(4).tolist()


def score(split):
    _, gold, base = load(Path("results/baseline") / split)
    with open(f"results/v8/{split}/scores.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(gold) == 1000
    assert {r["sample_id"]: float(r["gold"]) for r in rows} == gold
    sample = rng.integers(0, len(rows), (3000, len(rows)))
    g = np.array([float(r["gold"]) for r in rows])
    report = {"gold_mean": g.mean().item(), "gold_sd": g.std().item()}
    reps = {}
    for method in ["raw", "local", "v7", "v8"]:
        pred = (
            base
            if method == "raw"
            else {r["sample_id"]: float(r[method]) for r in rows}
        )
        p = np.array([pred[r["sample_id"]] for r in rows])
        reps[method] = qwk(g[sample], p[sample])
        report[method] = summarize(
            [dict(sample_id=k, gold=v) for k, v in gold.items()], pred
        )
        report[method]["qwk_ci95"] = interval(reps[method])
        report[method]["pred_sd"] = p.std().item()
    report["v8_minus_v7_ci95"] = interval(reps["v8"] - reps["v7"])
    return report, reps


if __name__ == "__main__":
    a, x = score("test")
    b, y = score("graduation")
    data = dict(
        cycling=a,
        graduation=b,
        graduation_minus_cycling_ci95={k: interval(y[k] - x[k]) for k in x},
    )
    Path("reports/transfer.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data["graduation_minus_cycling_ci95"], b["v8_minus_v7_ci95"])
