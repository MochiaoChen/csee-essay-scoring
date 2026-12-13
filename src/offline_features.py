"""Cache source-only predictions and text similarities, without target labels."""

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from style import predict_style
from train_v8 import split_data, raw
from cross_prompt import graduation


def kernel(texts, n):
    # Fixed feature space, independent of support and test term frequencies.
    x = HashingVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        n_features=2**20,
        binary=True,
        alternate_sign=False,
    ).transform(texts)
    return (x @ x[:n].T).toarray()


if __name__ == "__main__":
    train, _ = split_data()
    target = graduation(0, 4000)
    rows = target[:1000] + target[2000:]
    local = raw(joblib.load("data/v8.joblib"), rows)
    sim = kernel([r["essay"] for r in rows], 1000)
    style = predict_style(train, rows)
    np.savez(
        "data/offline.npz",
        ids=[r["sample_id"] for r in rows],
        local=local,
        style=style,
        sim=sim,
    )
