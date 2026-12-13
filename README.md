# CSEE Essay Scoring

How much does a local text model add to an LLM grader? On 1,000 held-out English essays about a cycling trip, combining the two raised quadratic weighted kappa (QWK) from 0.783 to 0.805. The change in mean absolute error (MAE) was smaller, at 0.013 points on a 20-point scale.

## Results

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
uv run --with-requirements requirements.txt python train_v8.py
uv run --with-requirements requirements.txt python score_v8.py local
```

## Optional paid evaluation

The following commands send the question and essay text to DeepSeek once per pending sample. Keep your key in the DEEPSEEK_API_KEY environment variable or a local .env file. No gold scores are sent. Only load the joblib model you trained locally.

```sh
uv run --with-requirements requirements.txt python score_v8.py prepare
uv run --with-requirements requirements.txt python evaluate.py data/test.csv --prompt system_prompt_v2.txt --output results/baseline/test
uv run --with-requirements requirements.txt python score_v8.py test 1000
```

Results appear under results/v8/test. Live outputs may vary even at temperature zero. The repository includes frozen calibration coefficients and aggregate reports. Individual responses, model binaries and essays stay local.

## Experimental design

- **Split.** From 6,711 prompt-2 essays, reserve 100 for exploration and 200 for development. [Split indices](split.json) are zero-based CSV data row positions. Keep the first occurrence of each remaining normalized text (lowercase ASCII letters only). Sort by SHA-256 of normalized text, take the first 1,000 for testing and train on 5,407. This removes exact normalized duplicates, but similar essays or shared authors may remain.
- **Local.** Fit Ridge regression on character 3–5 grams and word 1–3 grams with TF-IDF weighting.
- **v7.** Use the [rubric](system_prompt_v2.txt) and [request settings](settings.json). Fit a standardized ridge correction on the 100 exploration essays using raw score, unique word count and mean word length. Apply the [frozen coefficients](calibration.json), limit adjustments to two points and round to half points.
- **v8.** Average the unrounded local prediction and v7, expand deviations from 11.25 by a factor of 1.2, round to half points and clip to 0–20. Preserve a zero from v7. The scale was chosen on development data.
- **Limits.** This benchmark covers a single assignment. Vocabulary and length can influence scores independently of writing quality. Cross-prompt validity, fairness and robustness to gaming remain untested. Human review is appropriate for consequential decisions.

## Attribution and license

Original code and prompts are released under the [MIT License](LICENSE). The [CSEE dataset](https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay) is separately licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Observe its noncommercial terms when using the data. Split indices and calibration values were derived from CSEE for this research benchmark.

Changrong Xiao, Wenxing Ma, Qingping Song, Sean Xin Xu, Kunpeng Zhang, Yufang Wang and Qi Fu (2025). [Human-AI Collaborative Essay Scoring: A Dual-Process Framework with LLMs](https://doi.org/10.1145/3706468.3706507), LAK '25, pp. 293–305.
