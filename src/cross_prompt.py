"""Frozen CSEE transfer from cycling (2) to graduation (1)."""

import csv
import sys
from train_v8 import key, split_data, RESULTS
from score_v8 import evaluate


def graduation(start=0, stop=1000):
    split_data()  # Verify pinned source.
    with open("data/CSEE_data.csv", encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    cycling = {key(r) for r in source if r["prompt_id"] == "2"}
    pool = {}
    for r in source:
        if r["prompt_id"] == "1":
            k = key(r)
            pool.setdefault(
                k,
                dict(
                    sample_id=k,
                    prompt=r["prompt"],
                    essay=r["essay"],
                    gold=float(r["overall_score"]),
                ),
            )
    ids = sorted(pool.keys() - cycling)
    print(len(pool), "unique,", len(pool) - len(ids), "also in cycling")
    return [pool[k] for k in ids[start:stop]]


if __name__ == "__main__":
    rows = graduation(1000, 2000) if sys.argv[1] == "fresh" else graduation()
    if sys.argv[1] in ("prepare", "fresh"):
        with open(
            "data/fresh.csv" if sys.argv[1] == "fresh" else "data/graduation.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "prompt", "essay", "overall_score"])
            for r in rows:
                writer.writerow([r["sample_id"], r["prompt"], r["essay"], r["gold"]])
    elif sys.argv[1] == "test":
        evaluate(rows, RESULTS / "baseline/graduation", "graduation")
