"""Compare one adapter with frozen models using the same 500 support labels."""

import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from offline import stats, summary
from transfer_report import qwk, interval
from train_v8 import split_data
from cross_prompt import graduation
from experiments import rounded


def compare(y, preds, reference="frozen"):
    rng = np.random.default_rng(20261213)
    indices = rng.integers(len(y), size=(1500, len(y)))
    out = {}
    for name, p in preds.items():
        out[name] = {k: v["mean"] for k, v in summary([stats(y, p)]).items()}
        if name != reference:
            a, b = rounded(p)[indices], rounded(preds[reference])[indices]
            gold = y[indices]
            out[name]["qwk_delta_ci95"] = interval(qwk(gold, a) - qwk(gold, b))
            out[name]["mae_delta_ci95"] = interval(
                (abs(gold - a) - abs(gold - b)).mean(axis=1)
            )
    return out


def matched_features():
    train, _ = split_data()
    rows = graduation(0, 6552)
    x = np.load("data/minilm.npz")
    style = np.load("data/style_all.npz")
    adapter = np.load("data/lora.npz")
    assert list(style["ids"]) == list(adapter["ids"]) == [r["sample_id"] for r in rows]
    assert list(x["ids"]) == [r["sample_id"] for r in train + rows]
    ix = adapter["ix"]
    assert len(np.unique(ix)) == len(ix) == 500 and ix.min() >= 0 and ix.max() < 1000
    z = x["vectors"].astype(float)
    source = Ridge(alpha=1).fit(z[: len(train)], [r["gold"] for r in train])
    emb = z[len(train) :]
    y = np.array([r["gold"] for r in rows])
    features = np.c_[style["pred"], source.predict(emb), 2 * emb]
    return features, y, ix, adapter


if __name__ == "__main__":
    features, y, ix, adapter = matched_features()
    frozen = Ridge(alpha=4).fit(features[ix], y[ix]).predict(features[4000:])
    lora = adapter["pred"][4000:].astype(float)
    predictions = dict(frozen=frozen, lora=lora, average=(lora + frozen) / 2)
    for j in (1, 2):
        repeat = np.load(f"data/lora{j}.npz")
        assert np.array_equal(repeat["ix"], ix) and np.array_equal(
            repeat["ids"], adapter["ids"]
        )
        values = repeat["pred"][4000:].astype(float)
        predictions[f"lora{j}"] = values
        predictions[f"average{j}"] = (frozen + values) / 2
    predictions["ensemble"] = np.mean(
        [lora, predictions["lora1"], predictions["lora2"]], axis=0
    )
    predictions["blend"] = (frozen + predictions["ensemble"]) / 2
    result = compare(y[4000:], predictions)
    print(result)
    Path("reports/matched.json").write_text(json.dumps(result, indent=2) + "\n")
