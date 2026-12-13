# DeBERTa and Qwen as essay regressors

## Results on 2,552 graduation essays

| Model | QWK ↑ | MAE ↓ | Mean error for scores ≥15 | Recall in top 255 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM LoRA | 0.7112 | 1.674 | −2.17 | 42.3% |
| DeBERTa-v3-base | 0.6774 | 1.669 | −3.58 | 51.9% |
| Qwen3-0.6B LoRA | 0.6158 | 1.700 | −3.64 | 44.2% |
| DeBERTa + Qwen | 0.6594 | 1.651 | −3.60 | 49.4% |
| All three | 0.7010 | 1.566 | −3.13 | 50.0% |

Relative to MiniLM alone, averaging all three lowered MAE by 0.107 (paired 95% interval for the change −0.141 to −0.072) but also reduced QWK by 0.010. Neither new model identified any of the 156 high scorers at the fixed threshold of 15. Ranking by unrounded DeBERTa output placed 81 of them in the top 255, versus 66 for MiniLM. Ranking and thresholding answer different questions. No threshold was tuned on this set.

See [aggregate metrics](../reports/backbones.json). High-score recall counts human scores of 15 or higher. The review budget is the floor of 10% of all essays.

## Comparison design

The reference is the first [MiniLM LoRA](minilm.md) seed. All three use 5,407 cycling training essays, 500 graduation support essays and the same 2,552 graduation evaluation essays. The evaluation set has already informed earlier analysis. These results are exploratory. A single run per larger backbone cannot quantify training variance or establish a model-size effect.

Both new runs use an NVIDIA L4, bfloat16 autocast, length-grouped batches of 32, a 256-token cap, masked mean pooling, layer normalization without learned affine parameters, and a linear head. The input is essay text alone. Qwen uses hidden states rather than generated answers. The loss is squared error on (score − 11) / 3. Two source epochs precede three support epochs. AdamW and its warmup/decay schedule restart for adaptation. The head learning rate is 0.0003.

| Backbone | Update | Source LR | Target LR |
| --- | --- | ---: | ---: |
| microsoft/deberta-v3-base | All parameters | 0.000015 | 0.000008 |
| Qwen/Qwen3-0.6B | Rank-8 LoRA on query and value projections | 0.0002 | 0.0001 |

The tokenizer, training rates and regression heads differ from MiniLM. The pair and three-model averages use continuous scores before clipping and rounding to half points. Bootstrap intervals resample paired test essays 1,500 times, conditional on these fitted models.

## Run on Colab

Use the repository root, the pinned CSEE CSV from the README, and the original MiniLM predictions from the first seed. The MiniLM file is only required during comparison. Download the pinned public checkpoints with the included script. No DeepSeek credentials are needed.

```sh
python src/fetch_backbones.py
python src/backbones.py qwen
python src/backbones.py deberta
python src/compare_backbones.py
```

Use a CUDA runtime with PyTorch, SentencePiece and Transformers in addition to the repository requirements. Run one training job at a time. The Qwen job uses the Colab Transformers 5.24.1 runtime. The DeBERTa job uses a separate Transformers 4.57.3 installation and the slow SentencePiece tokenizer. Outputs under data/ include test predictions and checkpoints. Each checkpoint contains a regression head and the trainable backbone tensors saved in float16. Qwen requires the original frozen base to reconstruct the scorer. Reported predictions were collected before checkpoint compression.
