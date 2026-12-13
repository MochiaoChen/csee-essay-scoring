"""Compare frozen methods and repeated target-label calibration."""

import hashlib, json
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from compare import load
from cross_prompt import graduation
from train_v8 import raw, metrics
from score_v7 import calibrate_score
from score_v8 import fuse
from transfer_report import qwk


def read(folder, rows, prompt):
    meta, gold, d = load(Path("results") / folder)
    assert gold == {r["sample_id"]: r["gold"] for r in rows}
    assert (
        meta["system_prompt_sha256"]
        == hashlib.sha256(Path("prompts", prompt + ".txt").read_bytes()).hexdigest()
    )
    assert (
        meta["request_options"]
        == json.loads(Path("configs/settings.json").read_text())["request_options"]
    )
    return np.array([d[r["sample_id"]] for r in rows])


def rounded(p):
    return np.clip(np.round(p * 2) / 2, 0, 20)


def repeated(x, y, spread):
    rng = np.random.default_rng(20261213)
    draws = [rng.permutation(1000) for _ in range(100)]
    out = {}
    for n in (10, 25, 50, 100):
        stats = []
        for order in draws:
            ix = order[:n]
            model = Ridge(alpha=4).fit(x[ix], y[ix])
            p = model.predict(x[1000:])
            # Match the support-set score spread for quadratic agreement.
            scale = np.clip(y[ix].std() / max(model.predict(x[ix]).std(), 0.01), 1, 1.6)
            pred = (
                rounded(y[ix].mean() + scale * (p - y[ix].mean()))
                if spread
                else rounded(p)
            )
            g = y[1000:]
            stats.append(
                [qwk(g, pred), np.abs(pred - g).mean(), (pred - g)[g >= 15].mean()]
            )
        out[n] = {
            k: dict(mean=round(float(v.mean()), 5), sd=round(float(v.std()), 5))
            for k, v in zip(["qwk", "mae", "high_bias"], np.array(stats).T)
        }
    return out


if __name__ == "__main__":
    rows = graduation(0, 2000)
    test = rows[1000:]
    style = np.load("data/style.npz")
    assert list(style["ids"]) == [r["sample_id"] for r in rows]
    s = style["pred"]
    y = np.array([r["gold"] for r in rows])
    local = raw(joblib.load("data/v8.joblib"), rows)
    a = np.r_[
        read("baseline/graduation", rows[:1000], "system_prompt_v2"),
        read("fresh/v2", test, "system_prompt_v2"),
    ]
    b = read("fresh/neutral", test, "neutral")
    v7 = np.array([calibrate_score(r["essay"], v) for r, v in zip(rows, a)])
    v8 = fuse(local, v7)
    methods = dict(
        raw=a[1000:],
        neutral=b,
        local=local[1000:],
        style=s[1000:],
        v7=v7[1000:],
        v8=v8[1000:],
        style_fusion=fuse(s, v7)[1000:],
    )
    report = {"frozen": {}, "calibrated": {}}
    for name, p in methods.items():
        m = metrics(test, p)
        high = y[1000:] >= 15
        m["high_n"] = int(high.sum())
        m["high_bias"] = float((rounded(p) - y[1000:])[high].mean())
        report["frozen"][name] = m
        print(name, m["qwk"], m["mae"], m["high_bias"])
    for name, x in [
        ("v8", v8[:, None]),
        ("style", s[:, None]),
        ("style_raw", np.c_[s, a]),
    ]:
        result = repeated(x, y, True)
        report["calibrated"][name + "_plain"] = repeated(x, y, False)
        report["calibrated"][name] = result
        print(name, [(n, r["qwk"], r["mae"]["mean"]) for n, r in result.items()])
    Path("reports/adaptation.json").write_text(json.dumps(report, indent=2) + "\n")
