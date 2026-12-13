"""Score matched Colab outputs with paired bootstrap against MiniLM."""

import json
from pathlib import Path
import numpy as np
from cross_prompt import graduation
from matched import compare


def evaluate():
    rows = graduation(4000, 6552)
    ids = [r["sample_id"] for r in rows]
    mini = np.load("data/lora.npz")
    assert list(mini["ids"][4000:]) == ids
    preds = {"minilm_lora": mini["pred"][4000:].astype(float)}
    for name in ["deberta", "qwen"]:
        d = np.load(f"data/{name}.npz")
        assert np.array_equal(d["ix"], mini["ix"]) and list(d["ids"]) == ids
        preds[name] = d["pred"].astype(float)
        assert preds[name].shape == (2552,) and np.isfinite(preds[name]).all()
    preds["pair"] = (preds["deberta"] + preds["qwen"]) / 2
    preds["all"] = (preds["pair"] * 2 + preds["minilm_lora"]) / 3
    report = compare(
        np.array([r["gold"] for r in rows]), preds, reference="minilm_lora"
    )
    print(report)
    Path("reports/backbones.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
