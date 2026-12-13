"""Score UTF-8 graduation essays using a saved adapter."""

import argparse
import torch
from transformers import AutoTokenizer
from lora import make_model


def restore(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model, head = make_model()
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if set(saved["adapter"]) != expected:
        raise ValueError("Incompatible adapter")
    model.load_state_dict(saved["adapter"], strict=False)
    head.load_state_dict(saved["head"])
    return model.eval(), head.eval()


@torch.inference_mode()
def predict(texts, path="data/lora.pt"):
    model, head = restore(path)
    tok = AutoTokenizer.from_pretrained("data/minilm", local_files_only=True)
    batch = tok(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    )
    mask = batch.attention_mask.unsqueeze(-1)
    pooled = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
    return (head(pooled).flatten() * 3 + 11).tolist()


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("essay", type=Path)
    args = parser.parse_args()
    text = args.essay.read_text(encoding="utf-8")
    if not text.strip():
        parser.error("empty essay")
    print(min(20, max(0, round(2 * predict([text])[0]) / 2)))
