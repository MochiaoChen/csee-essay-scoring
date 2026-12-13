"""Matched total-only vs auxiliary trait supervision on frozen embeddings."""

import csv, json
from pathlib import Path
import torch
from torch import nn
import numpy as np
from sklearn.linear_model import Ridge
from matched import matched_features, compare
from train_v8 import split_data, key
from cross_prompt import graduation
from transfer_report import qwk

TRAITS = ["content", "language", "structure"]


def load_labels():
    lookup = {"1": {}, "2": {}}
    ids = {"1": set(), "2": set()}
    pairs = []
    with open("data/CSEE_data.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            p = r["prompt_id"]
            eid = r["essay_id"]
            assert eid not in ids[p]
            ids[p].add(eid)
            scores = [float(r[t + "_score"]) for t in TRAITS]
            assert sum(scores) == float(r["overall_score"])
            lookup[p].setdefault(key(r), (eid, scores))
    for p in ids:
        pairs.append({eid: sum(v) for eid, v in lookup[p].values()})
    common = sorted(pairs[0].keys() & pairs[1].keys())
    a, b = [np.array([d[i] for i in common]) for d in pairs]
    audit = dict(
        rows=sum(map(len, ids.values())),
        shared_ids=len(ids["1"] & ids["2"]),
        unique_text_pairs=len(common),
        cross_task_correlation=float(np.corrcoef(a, b)[0, 1]),
    )
    return lookup, audit


def fit(x, traits, source, support, test, seed, aux):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 3)
    )
    baseline = traits[source].mean(0)
    for ix, epochs, lr in [(source, 10, 0.002), (support, 10, 0.001)]:
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        for _ in range(epochs):
            for idx in ix[torch.randperm(len(ix))].split(64):
                err = model(x[idx]) + baseline - traits[idx]
                loss = err.sum(1).square().mean()
                if aux:
                    loss = loss + 3 * err.square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    model.eval()
    with torch.no_grad():
        return (model(x[test]) + baseline).numpy()


def run():
    torch.set_num_threads(2)
    features, y, ix, _ = matched_features()
    train, _ = split_data()
    rows = graduation(0, 6552)
    lookup, audit = load_labels()
    labels = [lookup["2"][r["sample_id"]] for r in train] + [
        lookup["1"][r["sample_id"]] for r in rows
    ]
    ids = np.array([i for i, _ in labels])
    t = np.array([s for _, s in labels])
    assert np.array_equal(t.sum(1), [r["gold"] for r in train + rows])
    n = len(train)
    support = n + ix
    test = np.arange(n + 4000, len(ids))
    shared = np.isin(ids[:n], ids[test])
    audit.update(
        test_size=len(test),
        source_test_overlap=int(shared.sum()),
        remaining_source=int((~shared).sum()),
    )
    print(audit, flush=True)
    x = features[ix]
    direct = Ridge(alpha=4).fit(x, y[ix]).predict(features[4000:])
    summed = Ridge(alpha=4).fit(x, t[support]).predict(features[4000:]).sum(1)
    audit["ridge_max_difference"] = float(np.max(abs(direct - summed)))
    assert np.allclose(direct, summed)
    report = dict(audit=audit)
    z = np.load("data/minilm.npz")["vectors"]
    for name, src in [
        ("original", np.arange(n)),
        (
            "same_size",
            np.sort(
                np.random.default_rng(20261213).choice(
                    n, (~shared).sum(), replace=False
                )
            ),
        ),
        ("exclude_shared", np.flatnonzero(~shared)),
    ]:
        if name == "exclude_shared":
            assert not set(ids[test]) & set(ids[src])
        scaled = torch.tensor(
            (z - z[src].mean(0)) / np.maximum(z[src].std(0), 0.001), dtype=torch.float32
        )
        preds = {}
        runs = {}
        for method in ["total", "auxiliary"]:
            values = np.stack(
                [
                    fit(
                        scaled,
                        torch.tensor(t, dtype=torch.float32),
                        torch.tensor(src),
                        torch.tensor(support),
                        torch.tensor(test),
                        seed,
                        method == "auxiliary",
                    )
                    for seed in range(5)
                ]
            )
            if method == "auxiliary":
                report[name + "_traits"] = {
                    k: dict(mae=float(np.mean(abs(values.mean(0)[:, j] - t[test, j]))))
                    for j, k in enumerate(TRAITS)
                }
            totals = values.astype(float).sum(2)
            preds[method] = totals.mean(0)
            runs[method] = [
                float(qwk(t[test].sum(1), np.clip(np.round(p * 2) / 2, 0, 20)))
                for p in totals
            ]
        report[name] = compare(t[test].sum(1), preds, reference="total")
        report[name + "_seed_qwk"] = runs
        print(name, report[name], flush=True)
    Path("reports/multitask.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
