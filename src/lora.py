"""One fixed Colab MiniLM LoRA run, with matched-support controls."""

import math, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from train_v8 import split_data
from cross_prompt import graduation
from offline import stats, summary


class Adapter(nn.Module):
    def __init__(self, layer, rank=8):
        super().__init__()
        self.layer = layer
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.layer(x) + 2 * self.up(self.down(x))


def make_model():
    model = AutoModel.from_pretrained("data/minilm", local_files_only=True)
    model.requires_grad_(False)
    for block in model.encoder.layer:
        att = block.attention.self
        att.query = Adapter(att.query)
        att.value = Adapter(att.value)
    return model, nn.Linear(model.config.hidden_size, 1)


def run(offset=0):
    seed = 20261213
    torch.manual_seed(seed + offset)
    rng = np.random.default_rng(seed)
    ix = rng.permutation(1000)[:500]
    train, _ = split_data()
    rows = graduation(0, 6552)
    valid = np.arange(4000, 6552)
    support = [rows[i] for i in ix]
    device = "cuda"
    print(torch.cuda.get_device_name(0), flush=True)
    tok = AutoTokenizer.from_pretrained("data/minilm", local_files_only=True)
    model, head = make_model()
    model.to(device)
    head.to(device)
    params = [p for p in model.parameters() if p.requires_grad] + list(
        head.parameters()
    )
    opt = torch.optim.AdamW(params, lr=0.001)
    print(device, sum(p.numel() for p in params), flush=True)

    def forward(batch):
        inputs = tok(
            [r["essay"] for r in batch],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        with torch.autocast(
            device_type=device,
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_bf16_supported(),
        ):
            h = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        pooled = (h.float() * mask).sum(1) / mask.sum(1)
        return head(pooled).flatten()

    start = time.monotonic()
    for epoch, data in enumerate([train, train, support, support, support]):
        model.train()
        if epoch == 2:
            opt = torch.optim.AdamW(params, lr=0.0005)
        order = rng.permutation(len(data))
        losses = []
        for j in range(0, len(data), 32):
            batch = [data[i] for i in order[j : j + 32]]
            gold = torch.tensor([(r["gold"] - 11) / 3 for r in batch], device=device)
            opt.zero_grad()
            loss = nn.functional.mse_loss(forward(batch), gold)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach().item())
        print(epoch, np.mean(losses), time.monotonic() - start, flush=True)
    torch.save(
        dict(
            adapter={
                k: p.detach().cpu()
                for k, p in model.named_parameters()
                if p.requires_grad
            },
            head=head.cpu().state_dict(),
            ix=ix.tolist(),
        ),
        f"data/lora{offset or ''}.pt",
    )
    head.to(device)
    model.eval()
    with torch.inference_mode():
        pred = np.concatenate(
            [
                forward(rows[j : j + 32]).cpu().numpy() * 3 + 11
                for j in range(0, len(rows), 32)
            ]
        )
    np.savez(
        f"data/lora{offset or ''}.npz",
        pred=pred,
        ix=ix,
        ids=[r["sample_id"] for r in rows],
    )
    print(summary([stats(np.array([r["gold"] for r in rows])[valid], pred[valid])]))


if __name__ == "__main__":
    import sys

    for offset in map(int, sys.argv[1:] or ["0"]):
        run(offset)
