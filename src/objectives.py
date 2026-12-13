"""Fixed-feature objective comparison, with separate scale controls."""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transfer_report import qwk
from experiments import rounded
from matched import matched_features, compare


def fit_predict(x, y, test, method, alpha=4):
    if method == "mse":
        return Ridge(alpha=alpha).fit(x, y).predict(test)
    center = x.mean(0)
    x = x - center
    test = test - center
    n, d = x.shape
    if method == "ordinal":
        # Shared slope for P(Y >= k/2); ordered by prevalence at optimum.
        targets = (y[:, None] >= np.arange(1, 41) / 2).astype(float)

        def objective(v):
            w, b = v[:d], v[d:]
            z = (x @ w)[:, None] + b
            r = expit(z) - targets
            loss = (np.logaddexp(0, z) - targets * z).sum() / 40
            return loss + alpha / 2 * w @ w + 0.0005 * b @ b, np.r_[
                x.T @ r.mean(1) + alpha * w, r.sum(0) / 40 + 0.001 * b
            ]

        init = np.zeros(d + 40)
    elif method == "pairwise":
        hi, lo = np.where(y[:, None] > y)
        if not len(hi):
            return np.full(len(test), y.mean())
        scale = n / len(hi)

        def objective(w):
            z = x @ w
            diff = z[lo] - z[hi]
            r = expit(diff) * scale
            grad = np.bincount(lo, r, n) - np.bincount(hi, r, n)
            return scale * np.logaddexp(
                0, diff
            ).sum() + alpha / 2 * w @ w, x.T @ grad + alpha * w

        init = np.zeros(d)
    else:
        raise ValueError(method)
    res = minimize(
        objective,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 600, "ftol": 1e-10},
    )
    if not res.success:
        raise RuntimeError(res.message)
    w = res.x[:d]
    if method == "ordinal":
        return expit((test @ w)[:, None] + np.sort(res.x[d:])[::-1]).sum(1) / 2
    # Ranking alone has no absolute units. Fit an affine map on support.
    return np.polyval(np.polyfit(x @ w, y, 1), test @ w)


def run():
    x, y, ix, _ = matched_features()
    train, labels, test = x[ix], y[ix], x[4000:]
    preds = {}
    cv = {}
    for method in ["mse", "ordinal", "pairwise"]:
        candidates = {}
        for alpha in [0.04, 0.4, 4, 40]:
            oof = np.zeros(len(ix))
            for a, b in KFold(5, shuffle=True, random_state=20261213).split(train):
                oof[b] = fit_predict(train[a], labels[a], train[b], method, alpha)
            candidates[alpha] = (float(qwk(labels, rounded(oof))), oof)
        best = max(candidates, key=lambda k: candidates[k][0])
        cv[method] = dict(selected=best, qwk={a: r[0] for a, r in candidates.items()})
        print(method, cv[method], flush=True)
        for tag, alpha in [(method, 4), (method + "_cv", best)]:
            p = fit_predict(train, labels, test, method, alpha)
            preds[tag] = p
            oof = candidates[alpha][1]
            preds[tag + "_spread"] = (
                labels.mean() + (p - oof.mean()) * labels.std() / oof.std()
            )
    Path("reports/objectives_cv.json").write_text(json.dumps(cv, indent=2) + "\n")
    report = compare(y[4000:], preds, reference="mse")
    Path("reports/objectives.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, row in report.items():
        print(
            name,
            *[
                row[k]
                for k in [
                    "qwk",
                    "mae",
                    "high_bias",
                    "high_recall",
                    "high_fpr",
                    "review_recall",
                ]
            ],
            row.get("qwk_delta_ci95"),
        )


if __name__ == "__main__":
    run()
