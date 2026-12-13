"""Test incremental value of MiniLM on cached LLM data and unused essays."""

import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from offline import stats, summary
from cross_prompt import graduation
from train_v8 import split_data
from experiments import read


def bench(features, y, start, stop):
    x = np.column_stack(features)
    rng = np.random.default_rng(20261213)
    orders = [rng.permutation(1000) for _ in range(100)]
    result = {}
    for n in [100, 500]:
        values = []
        for order in orders:
            ix = order[:n]
            fitted = Ridge(alpha=4).fit(x[ix], y[ix])
            pred = fitted.predict(x[start:stop])
            values.append(stats(y[start:stop], pred))
        result[n] = summary(values)
        print(
            n,
            *(
                result[n][k]["mean"]
                for k in ("qwk", "mae", "high_bias", "review_recall")
            ),
        )
    return result


if __name__ == "__main__":
    train, _ = split_data()
    rows = graduation(0, 6552)
    x = np.load("data/minilm.npz")
    style = np.load("data/style_all.npz")
    assert list(style["ids"]) == [r["sample_id"] for r in rows]
    assert list(x["ids"]) == [r["sample_id"] for r in train + rows]
    z = x["vectors"].astype(float)
    source = Ridge(alpha=1).fit(z[: len(train)], [r["gold"] for r in train])
    emb = z[len(train) :]
    semantic = source.predict(emb)
    y = np.array([r["gold"] for r in rows])
    writing = style["pred"]
    llm = np.r_[
        read("baseline/graduation", rows[:1000], "system_prompt_v2"),
        read("fresh/v2", rows[1000:2000], "system_prompt_v2"),
    ]
    report = {}
    for name, start, stop, base in [
        ("reuse", 1000, 2000, [writing[:2000], llm]),
        ("new", 4000, 6552, [writing]),
    ]:
        out = {"n": stop - start, "high_n": int(sum(y[start:stop] >= 15))}
        for k, p in [("semantic", semantic), ("style", writing)]:
            out[k] = summary([stats(y[start:stop], p[start:stop])])
            print(name, k, out[k]["qwk"], out[k]["mae"])
        for k, extra in [
            ("base", []),
            ("add_score", [semantic[:stop]]),
            ("add_vectors", [semantic[:stop], emb[:stop] * 2]),
        ]:
            print(name, k)
            out[k] = bench(base + extra, y, start, stop)
        report[name] = out
    Path("reports/semantic.json").write_text(json.dumps(report, indent=2) + "\n")
