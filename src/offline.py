"""Repeated adaptation on a third, fixed graduation split. No API calls."""

import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from cross_prompt import graduation
from transfer_report import qwk


def design(cache, labels, ix):
    """Only labels for support indices are passed to this estimator."""
    x = np.column_stack((cache["style"], cache["local"]))
    centered = (x - x[ix].mean(axis=0)) / 2
    # Dual ridge with unpenalized intercept, first on two scores alone,
    # then adding a character kernel that can learn target-specific patterns.
    base = centered @ centered[ix].T
    text = cache["sim"][:, ix]
    text = text - text[ix].mean(axis=0)
    text -= text.mean(axis=1, keepdims=True)
    for key, k in (("scores", base), ("scores_text", base + 4 * text)):
        weights = solve(
            k[ix] + 4 * np.eye(len(ix)), labels - labels.mean(), assume_a="pos"
        )
        pred = labels.mean() + k[1000:] @ weights
        yield key, pred
        if key == "scores_text":
            factor = np.clip(labels.std() / max(pred.std(), 0.1), 1, 1.5)
            yield "batch_spread", labels.mean() + factor * (pred - pred.mean())


def stats(g, p):
    top = np.argsort(-p, kind="stable")[: len(g) // 10]
    p = np.clip(np.round(2 * p) / 2, 0, 20)
    e = p - g
    return np.array(
        [
            qwk(g, p),
            abs(e).mean(),
            e.mean(),
            p.std(),
            e[g >= 15].mean(),
            abs(e[g >= 15]).mean(),
            e[g < 8].mean(),
            abs(e[g < 8]).mean(),
            np.mean(p[g >= 15] >= 15),
            np.mean(p[g < 15] >= 15),
            np.sum(g[top] >= 15) / np.sum(g >= 15),
            np.mean(g[top] >= 15),
        ]
    )


def summary(values):
    names = "qwk mae bias pred_sd high_bias high_mae low_bias low_mae high_recall high_fpr review_recall review_precision".split()
    return {
        k: dict(mean=round(float(v.mean()), 5), sd=round(float(v.std()), 5))
        for k, v in zip(names, np.array(values).T)
    }


def run():
    target = graduation(0, 4000)
    rows = target[:1000] + target[2000:]
    cache = dict(np.load("data/offline.npz"))
    assert list(cache["ids"]) == [r["sample_id"] for r in rows]
    assert len(set(cache["ids"])) == 3000
    y = np.array([r["gold"] for r in rows])
    g = y[1000:]
    result = dict(
        test=len(g),
        high_n=int(sum(g >= 15)),
        low_n=int(sum(g < 8)),
        gold_sd=float(g.std()),
        gold_mean=float(g.mean()),
    )
    for k in ["local", "style"]:
        result[k] = summary([stats(g, cache[k][1000:])])
    rng = np.random.default_rng(20261213)
    orders = [rng.permutation(1000) for _ in range(100)]
    for n in [10, 25, 50, 100, 250, 500]:
        samples = {}
        for order in orders:
            ix = order[:n]
            for k, p in design(cache, y[ix], ix):
                samples.setdefault(k, []).append(stats(g, p))
        result[n] = {k: summary(v) for k, v in samples.items()}
        print(
            n,
            [
                (
                    k,
                    round(r["qwk"]["mean"], 4),
                    r["mae"]["mean"],
                    r["high_bias"]["mean"],
                )
                for k, r in result[n].items()
            ],
            flush=True,
        )
    Path("reports/offline.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
