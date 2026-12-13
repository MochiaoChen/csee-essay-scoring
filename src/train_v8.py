import csv, json, re, hashlib
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline, FeatureUnion
import joblib
from calibration_core import RESULTS, summarize


def key(row):
    return hashlib.sha256(
        re.sub("[^a-z]", "", row["essay"].lower()).encode()
    ).hexdigest()


def split_data():
    path = Path("data/CSEE_data.csv")
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "ddca4267564ceedd251b6f3ff366043590d5014f4e4be53e74279cf4178d3e74"
    ):
        raise ValueError("Expected the pinned CSEE CSV. See README.")
    indices = json.loads(Path("configs/split.json").read_text())
    excluded = set(indices["explore"] + indices["dev"])
    pool = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for j, r in enumerate(csv.DictReader(f)):
            k = key(r)
            if r["prompt_id"] == "2" and j not in excluded and k not in pool:
                pool[k] = dict(
                    sample_id=k,
                    prompt=r["prompt"],
                    essay=r["essay"],
                    gold=float(r["overall_score"]),
                )
    ordered = [pool[k] for k in sorted(pool)]
    assert len(ordered) == 6407
    return ordered[1000:], ordered[:1000]


def build():
    return make_pipeline(
        FeatureUnion(
            [
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(3, 5),
                        min_df=6,
                        lowercase=False,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 3),
                        min_df=3,
                        token_pattern=r"\w+|[^\w\s]",
                        sublinear_tf=True,
                    ),
                ),
            ]
        ),
        Ridge(alpha=0.45, solver="lsqr", tol=1e-5),
    )


def raw(model, rows):
    return model.predict([i["essay"] for i in rows])


def metrics(rows, x):
    return summarize(
        rows,
        {
            r["sample_id"]: float(v)
            for r, v in zip(rows, np.clip(np.round(x * 2) / 2, 0, 20))
        },
    )


if __name__ == "__main__":
    train, test = split_data()
    print(len(train), len(test), flush=True)
    model = build().fit([i["essay"] for i in train], [i["gold"] for i in train])
    joblib.dump(model, "data/v8.joblib")
    print(metrics(test, raw(model, test)))
