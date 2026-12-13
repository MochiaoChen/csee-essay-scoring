"""CUDA training on the matched MiniLM split."""

import sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel
from train_v8 import split_data
from cross_prompt import graduation
from lora import Adapter


def run(name):
    assert name in ("qwen", "deberta")
    seed = 20261213
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ix = rng.permutation(1000)[:500]
    train, _ = split_data()
    rows = graduation(0, 6552)
    support = [rows[i] for i in ix]
    test = rows[4000:]
    folder = "data/" + name
    q = name == "qwen"
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=q)
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16 if q else torch.float32
    )
    if q:
        model.config.use_cache = False
        model.requires_grad_(False)
        for block in model.layers:
            att = block.self_attn
            att.q_proj = Adapter(att.q_proj)
            att.v_proj = Adapter(att.v_proj)
    model.cuda()
    head = nn.Linear(model.config.hidden_size, 1).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    print(
        name,
        torch.cuda.get_device_name(),
        sum(p.numel() for p in params + list(head.parameters())),
        flush=True,
    )

    def encode(data):
        return tok(
            [r["essay"] for r in data],
            truncation=True,
            max_length=256,
            return_token_type_ids=False,
        )["input_ids"]

    def forward(tokens, idx):
        batch = tok.pad(
            {"input_ids": [tokens[i] for i in idx]},
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        ).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        pooled = (hidden.float() * mask).sum(1) / mask.sum(1)
        return head(nn.functional.layer_norm(pooled, (pooled.shape[-1],))).flatten()

    start = time.monotonic()
    for data, epochs, lr in [
        (train, 2, 2e-4 if q else 1.5e-5),
        (support, 3, 1e-4 if q else 8e-6),
    ]:
        tokens = encode(data)
        y = torch.tensor([(r["gold"] - 11) / 3 for r in data], device="cuda")
        opt = torch.optim.AdamW(
            [{"params": params, "lr": lr}, {"params": head.parameters(), "lr": 3e-4}],
            fused=True,
        )
        steps = epochs * ((len(data) + 31) // 32)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda i: min(
                (i + 1) / max(1, steps * 0.08), max(0.1, (steps - i) / (steps * 0.92))
            ),
        )
        for epoch in range(epochs):
            model.train()
            order = sorted(rng.permutation(len(data)), key=lambda i: len(tokens[i]))
            batches = [order[i : i + 32] for i in range(0, len(order), 32)]
            rng.shuffle(batches)
            losses = []
            for j, idx in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(forward(tokens, idx), y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(
                    params + list(head.parameters()), 1, error_if_nonfinite=True
                )
                opt.step()
                sched.step()
                losses.append(loss.detach().item())
                if j % 50 == 0 or j == len(batches) - 1:
                    print(
                        len(data),
                        epoch,
                        j,
                        round(np.mean(losses), 4),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    model.eval()
    tokens = encode(test)
    with torch.inference_mode():
        p = np.concatenate(
            [
                forward(tokens, range(j, min(j + 32, len(test)))).cpu().numpy() * 3 + 11
                for j in range(0, len(test), 32)
            ]
        )
    np.savez(folder + ".npz", ids=[r["sample_id"] for r in test], pred=p, ix=ix)
    torch.save(
        dict(
            weights={
                k: v.detach().cpu().half()
                for k, v in model.named_parameters()
                if v.requires_grad
            },
            head=head.cpu().state_dict(),
        ),
        folder + ".pt",
    )
    print("done", name, Path(folder + ".pt").stat().st_size, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
