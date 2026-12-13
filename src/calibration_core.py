"""Fit a bounded correction on Explore only. No extra API calls."""

import re
from pathlib import Path
from statistics import mean, pstdev
from evaluate import summarize

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def features(row, score):
    words = re.findall("[a-z]+", row["essay"].lower())
    return [score, len(set(words)), sum(map(len, words)) / max(len(words), 1)]


def fit(data):
    x, y = zip(*data)
    centers = list(map(mean, zip(*x)))
    scales = list(map(pstdev, zip(*x)))
    z = [[(a - b) / c for a, b, c in zip(row, centers, scales)] for row in x]
    cols = list(zip(*z))
    weights = [0.0] * len(cols)
    bias = mean(y)
    # Coordinate descent for standardized ridge regression.
    for _ in range(60):
        for j, col in enumerate(cols):
            weights[j] = sum(
                a
                * (
                    target
                    - bias
                    - sum(w * b for k, (w, b) in enumerate(zip(weights, row)) if k != j)
                )
                for a, target, row in zip(col, y, z)
            ) / (len(y) * 1.1)
    return dict(centers=centers, scales=scales, weights=weights, bias=bias)


def predict(x, model):
    score = x[0]
    if score == 0:
        return 0.0
    delta = model["bias"] + sum(
        w * (a - b) / c
        for w, a, b, c in zip(model["weights"], x, model["centers"], model["scales"])
    )
    return min(20.0, max(0.0, round(2 * (score + max(-2.0, min(2.0, delta)))) / 2))
