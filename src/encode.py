"""Frozen MiniLM sentence embeddings, offline after model download."""

import time
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
from train_v8 import split_data
from cross_prompt import graduation


@torch.inference_mode()
def encode(rows):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("data/minilm", local_files_only=True)
    model = (
        AutoModel.from_pretrained("data/minilm", local_files_only=True)
        .eval()
        .to(device)
    )
    if device == "mps":
        model.half()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["essay"]))
    vectors = np.empty((len(rows), model.config.hidden_size), dtype=np.float32)
    start = time.monotonic()
    for j in range(0, len(order), 32):
        ix = order[j : j + 32]
        batch = tokenizer(
            [rows[i]["essay"] for i in ix],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        hidden = model(**batch).last_hidden_state.float()
        mask = batch.attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        vectors[ix] = torch.nn.functional.normalize(pooled).cpu().numpy()
        if j % 1024 == 0 or j == 96:
            print(device, j + len(ix), round(time.monotonic() - start, 2), flush=True)
    assert np.isfinite(vectors).all()
    return vectors


if __name__ == "__main__":
    train, _ = split_data()
    rows = train + graduation(0, 6552)
    np.savez(
        "data/minilm.npz", ids=[r["sample_id"] for r in rows], vectors=encode(rows)
    )
