"""Compare complete paired runs on the same dataset and request settings."""
import argparse
import csv
import json
from pathlib import Path

from evaluate import parse_score, summarize


def load(folder):
    metadata = json.loads((folder / "run.json").read_text())
    metrics = json.loads((folder / "metrics.json").read_text())
    gold, scores = {}, {}
    with (folder / "predictions.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            key = row["sample_id"]
            if not key or key in gold or row["error"]:
                raise ValueError(f"Invalid or duplicate sample in {folder}: {key}")
            gold[key] = parse_score(row["gold"])
            scores[key] = parse_score(row["prediction"])
    if not gold or len(gold) != metrics["samples"]:
        raise ValueError(f"Incomplete predictions in {folder}")
    return metadata, gold, scores


def compare(base, candidate):
    meta, gold, before = load(base)
    other, labels, after = load(candidate)
    if gold != labels or any(meta[k] != other[k] for k in ("dataset_sha256", "request_options")):
        raise ValueError("Mismatched samples, labels, dataset or request settings")
    report = {}
    for lo, hi in [(0, 21), (0, 8), (8, 12), (12, 15), (15, 21)]:
        ids = [k for k, g in gold.items() if lo <= g < hi]
        rows = [dict(sample_id=k, gold=gold[k]) for k in ids]
        delta = [abs(after[k]-gold[k]) - abs(before[k]-gold[k]) for k in ids]
        name = "all" if (lo, hi) == (0, 21) else f"{lo}_to_lt_{hi}"
        report[name] = dict(base=summarize(rows, before), candidate=summarize(rows, after),
                            improved=sum(d < 0 for d in delta), tied=delta.count(0),
                            worsened=sum(d > 0 for d in delta))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.base, args.candidate), indent=2))
