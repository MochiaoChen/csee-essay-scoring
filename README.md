# CSEE Essay Scoring

How much does a local text model add to an LLM grader? On 1,000 held-out English essays about a cycling trip, combining the two raised quadratic weighted kappa (QWK) from 0.783 to 0.805. The change in mean absolute error (MAE) was smaller, at 0.013 points on a 20-point scale.

## Transfer to a new assignment

Cycling-trained v8 achieved **0.740 QWK** on the first 1,000 graduation essays and **0.668** on a second, disjoint 1,000. Both tasks are English emails. A new topic and different communicative goals were enough to expose substantial scoring errors.

| Graduation evaluation, second set | QWK ↑ | MAE ↓ |
| --- | ---: | ---: |
| Original rubric | 0.612 | 2.030 |
| Topic-neutral rubric | 0.586 | 2.115 |
| Local word and character model | 0.359 | 2.422 |
| Local writing features | 0.614 | 1.750 |
| Frozen v8 | 0.668 | 1.683 |
| Writing features + Flash, 100 labels, plain Ridge | 0.687 | **1.635** |
| Same calibration with score spread adjustment | **0.706** | 1.754 |

The last two rows average 100 support samples. Matching the score spread improved agreement while increasing absolute error. See [transfer experiments and reproduction](docs/transfer.md), [bootstrap results](reports/transfer.json) and [all calibration runs summarized](reports/adaptation.json).

## Offline grading and human review

On a third set of 2,000 graduation essays, reviewing the highest-ranked 10% by frozen writing features found 54 of 110 essays graded at least 15 by humans. Adding 500 target labels and a character kernel raised that count to about 56. Batch adjustment improved threshold recall but left the ranking unchanged. See the [offline study](docs/offline.md) and [results](reports/offline.json).

## MiniLM and LoRA

On 2,552 additional graduation essays with the same 500 training labels, three MiniLM adapters averaged together achieved QWK 0.710 versus 0.675 for frozen features. Blending their predictions with the frozen model reduced MAE from 1.668 to 1.611. See the [Colab experiment](docs/minilm.md) and [matched comparisons](reports/matched.json).

## Larger models on the same essays

On the matched 2,552 essays, MiniLM LoRA had higher QWK (0.711) than fully fine-tuned DeBERTa-v3-base (0.677) or Qwen3-0.6B LoRA (0.616). Averaging all three gave the lowest MAE in this comparison (1.566). See [training and high-score analysis](docs/backbones.md).

## Scoring objectives

On frozen features, ordinal regression and pairwise ranking yielded similar agreement to squared error. Rescaling scores improved high-score recall but increased absolute error and false positives. See the [controlled comparison](docs/objectives.md).

## Trait supervision and split audit

The original splits separate normalized essay texts. Across prompts, 1,986 of 2,552 graduation test IDs also occur in cycling training. Author identity is unconfirmed. [Removing matching IDs and testing auxiliary trait supervision](docs/multitask.md) gave similar QWK to a size-matched control. The public CSV lacks separate rater scores.

## Cycling results

| Method | QWK ↑ | MAE ↓ | Within 2 points |
| --- | ---: | ---: | ---: |
| DeepSeek Flash with v2 rubric | 0.7354 | 1.5465 | 75.6% |
| Local TF-IDF + Ridge | 0.7643 | 1.4085 | 78.7% |
| Calibrated Flash (v7) | 0.7826 | 1.3915 | **80.7%** |
| Fusion (v8) | **0.8055** | **1.3790** | 80.5% |

See [raw results](reports/raw1000.json) and [comparison by score band](reports/test1000.json). All four methods use the same test set. The first 300 essays were evaluated before the remaining 700, with the fusion rule fixed throughout. The initial subset scored higher (v8 QWK 0.8372).

## Reproduce locally

Run from the repository root with [uv](https://docs.astral.sh/uv/). The CSV is pinned by revision and checked by SHA-256. Training and local evaluation require no API key.

```sh
mkdir -p data
curl -fL https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay/resolve/4b3c29ea6aa66862ab77fe789efd127188fe0adf/CSEE_data.csv -o data/CSEE_data.csv
uv run --with-requirements requirements.txt python src/train_v8.py
uv run --with-requirements requirements.txt python src/score_v8.py local
```

## Optional paid evaluation

The following commands send the question and essay text to DeepSeek once per pending sample. Keep your key in the DEEPSEEK_API_KEY environment variable or a local .env file. No gold scores are sent. Only load the joblib model you trained locally.

```sh
uv run --with-requirements requirements.txt python src/score_v8.py prepare
uv run --with-requirements requirements.txt python src/evaluate.py data/test.csv --prompt prompts/system_prompt_v2.txt --output results/baseline/test
uv run --with-requirements requirements.txt python src/score_v8.py test 1000
```

Results appear under results/v8/test. Live outputs may vary even at temperature zero. The repository includes frozen calibration coefficients and aggregate reports. Individual responses, model binaries and essays stay local.

## Experimental design

- **Split.** From 6,711 prompt-2 essays, reserve 100 for exploration and 200 for development. [Split indices](configs/split.json) are zero-based CSV data row positions. Keep the first occurrence of each remaining normalized text (lowercase ASCII letters only). Sort by SHA-256 of normalized text, take the first 1,000 for testing and train on 5,407. This removes exact normalized duplicates, but similar essays or shared authors may remain.
- **Local.** Fit Ridge regression on character 3–5 grams and word 1–3 grams with TF-IDF weighting.
- **v7.** Use the [rubric](prompts/system_prompt_v2.txt) and [request settings](configs/settings.json). Fit a standardized ridge correction on the 100 exploration essays using raw score, unique word count and mean word length. Apply the [frozen coefficients](configs/calibration.json), limit adjustments to two points and round to half points.
- **v8.** Average the unrounded local prediction and v7, expand deviations from 11.25 by a factor of 1.2, round to half points and clip to 0–20. Preserve a zero from v7. The scale was chosen on development data.
- **Limits.** The original training data covers one assignment. Vocabulary and length can influence scores independently of writing quality. The transfer experiment covers one additional assignment. Fairness and robustness to gaming remain untested. Human review is appropriate for consequential decisions.

## Repository layout

- [src](src/) contains scoring, training and experiment scripts.
- [prompts](prompts/) contains grading rubrics. [configs](configs/) holds split indices, frozen calibration and API settings.
- [reports](reports/) contains aggregate metrics. The local data and results directories are ignored.
- [tests](tests/) runs offline with `PYTHONPATH=src uv run --with-requirements requirements.txt python -m unittest discover -s tests`.

## Attribution and license

Original code and prompts are released under the [MIT License](LICENSE). The [CSEE dataset](https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay) is separately licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Observe its noncommercial terms when using the data. Split indices and calibration values were derived from CSEE for this research benchmark.

Changrong Xiao, Wenxing Ma, Qingping Song, Sean Xin Xu, Kunpeng Zhang, Yufang Wang and Qi Fu (2025). [Human-AI Collaborative Essay Scoring: A Dual-Process Framework with LLMs](https://doi.org/10.1145/3706468.3706507), LAK '25, pp. 293–305.
