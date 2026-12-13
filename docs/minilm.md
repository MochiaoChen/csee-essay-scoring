# MiniLM on graduation essays

We compared frozen MiniLM features with rank-8 LoRA on a Colab NVIDIA L4. The fixed evaluation set is graduation positions 4,001–6,552 in the [deduplicated ordering](transfer.md). All methods below used the same 500 labels drawn from positions 1–1,000. Frozen results were inspected before the adapter experiment. This is an exploratory comparison on one target topic.

| Method | QWK | MAE | Mean error for human scores ≥15 |
|---|---:|---:|---:|
| Frozen features + Ridge | 0.6755 | 1.668 | −2.96 |
| LoRA, first seed | 0.7112 | 1.674 | −2.17 |
| Mean prediction of three adapters | 0.7102 | 1.672 | −2.20 |
| Equal blend of that mean and frozen prediction | 0.7105 | 1.611 | −2.58 |

The three adapter runs achieved QWK 0.7073–0.7112. LoRA alone did not reduce overall MAE. Blending reduced MAE by 0.057 points, with a paired 1,500-resample bootstrap interval for the change of [−0.079, −0.036]. The interval conditions on the selected training set and predictions. [Matched results](../reports/matched.json) include each seed and its individual blend.

## Methods

- We use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) with 256-token truncation and masked mean pooling. The frozen model combines writing features, a cycling-trained ridge score and twice the normalized embedding. The final Ridge uses alpha 4.
- LoRA modifies query and value projections in six layers with rank 8 and multiplier 2. A linear head on unnormalized pooled states predicts standardized scores. The adapters and head have 74,113 trainable parameters. AdamW trains for two epochs on 5,407 cycling essays at 0.001 and three on 500 graduation essays at 0.0005. Initialization varies across three seeds, with fixed data and shuffle order. No LLM calls enter this comparison.
- The [separate frozen study](../reports/semantic.json) averages 100 draws per support size. On the 2,552 essays, 500 labels and embeddings raised mean QWK from 0.646 to 0.685. On the older 1,000-essay set with cached Flash scores, QWK rose from 0.692 to 0.705. These are different samples and conditions.

## Reproduction

Follow the README data setup and [NLTK setup](transfer.md). Use a CUDA runtime for LoRA. Install the repository requirements, PyTorch and Transformers (frozen extraction used Transformers 4.57.3 on Apple MPS). Run from the repository root. Model files, weights and per-essay predictions remain under the ignored data directory.

```sh
mkdir -p data/minilm
for file in config.json tokenizer.json tokenizer_config.json vocab.txt special_tokens_map.json model.safetensors; do
  curl -fsSL "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/$file" -o "data/minilm/$file"
done
python src/style.py --all
python src/encode.py
python src/lora.py 0 1 2
python src/matched.py
```

The GPU step can run separately. Copy the three resulting data/lora*.npz files back before running matched.py. Keep data/lora.pt for single-adapter CPU inference using `python src/predict_lora.py essay.txt`. The optional `python src/semantic.py` requires both previous graduation v2 API runs. Floating-point results can vary across devices.
