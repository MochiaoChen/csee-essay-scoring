"""Train a lexical-identity-free model using cycling labels only."""

import re
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.sparse import hstack
from cross_prompt import graduation
from train_v8 import split_data

nltk.data.path.insert(0, "data/nltk")
tokenize = nltk.tokenize.TreebankWordTokenizer().tokenize


def extract(text):
    words = re.findall("[a-z]+", text.lower())
    n = max(len(words), 1)
    sentences = [s for s in re.split(r"[.!?\n]+", text) if s.strip()]
    tags = [tag for _, tag in nltk.pos_tag(tokenize(text))]
    verbs = sum(t.startswith("VB") for t in tags)
    # Surface proxies only. A modal followed by an inflected verb, repeated
    # function words, and common agreement slips are imperfect error cues.
    flags = [
        r"\b(?:can|could|should|would|must)\s+\w+(?:ing|ed)\b",
        r"\b(the|a|to|of|is|and|in)\s+\1\b",
        r"\b(?:(?:we|they|you)\s+is|(?:he|she|it)\s+are|i\s+is)\b",
        r"[,.!?][a-zA-Z]",
        r"[.!?]\s+[a-z]",
    ]
    features = [
        n,
        len(set(words)),
        sum(map(len, words)) / n,
        len(sentences),
        n / max(1, len(sentences)),
        verbs / n,
        verbs / max(1, len(sentences)),
        len(set(tags)),
        sum(
            w in {"because", "when", "if", "although", "while", "which", "who", "that"}
            for w in words
        )
        / n,
    ]
    features.extend(
        len(re.findall(p, text, re.I if j < 3 else 0)) / n for j, p in enumerate(flags)
    )
    return " ".join(tags), features


def predict_style(train, target):
    tags, dense = zip(*(extract(r["essay"]) for r in train + target))
    n = len(train)
    vec = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        ngram_range=(1, 3),
        min_df=5,
        lowercase=False,
    )
    vec.fit(tags[:n])
    scaler = StandardScaler().fit(dense[:n])
    x = hstack([vec.transform(tags), scaler.transform(dense) * 0.1], format="csr")
    model = Ridge(alpha=1, solver="lsqr", tol=1e-5).fit(
        x[:n], [r["gold"] for r in train]
    )
    return model.predict(x[n:])


if __name__ == "__main__":
    train, _ = split_data()
    import sys

    full = "--all" in sys.argv
    target = graduation(0, 6552 if full else 2000)
    np.savez(
        "data/style_all.npz" if full else "data/style.npz",
        ids=[r["sample_id"] for r in target],
        pred=predict_style(train, target),
    )
