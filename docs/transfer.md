# From cycling advice to graduation design

## Design

The source task asks for consolation and practical advice. The target task asks for graduation ceremony ideas and reasons. We kept the same 0–20 scale and the same Flash settings. The local models use only the 5,407 cycling training essays.

Of 6,559 graduation essays, 6,553 had unique normalized texts. We removed one match with cycling and sorted by the same normalized SHA-256 key as the source split. Positions 1–1,000 were the original transfer test. Once its results had been inspected, this set became the support pool for calibration. Positions 1,001–2,000 form the separate evaluation set for the new experiments. No support essay appears in this second set. Neither author overlap nor near duplicates were checked.

On the first set, v8 dropped from 0.805 to 0.740 QWK compared with cycling. The 95% bootstrap interval for the change was −0.106 to −0.024, from 3,000 independent resamples per assignment. On the second set, frozen v8 scored 0.668 and underestimated the 46 essays with human scores of at least 15 by 3.60 points on average. This variation cautions against treating a single set as representative.

## Three experiments on the second set

1. **Rubric.** We replaced the cycling-specific examples with [generic instructions](../prompts/neutral.txt). Raw QWK fell from 0.612 to 0.586. Each prompt was run once per essay. A single run cannot separate model variability from wording effects.
2. **Writing features.** We replaced identity-bearing character and word n-grams with part-of-speech n-grams, length, vocabulary diversity, clause and sentence complexity proxies, and five heuristic error rates. The flags can miss errors or fire on valid constructions. The [local estimator](../src/style.py) improved QWK from 0.359 to 0.614. The feature set and regularization changed together, so individual feature contributions remain unknown. Replacing the local component in frozen v8 increased QWK to 0.685 but raised MAE to 1.743.
3. **Few-shot calibration.** We fit Ridge with alpha 4 to the local writing prediction and raw v2 Flash score using target labels. Examples stay outside the LLM prompt. The table averages 100 seeded permutations of the support pool with nested sample sizes. SD measures variation across support draws on one fixed evaluation set.

| Labels | Plain QWK ± SD | Plain MAE | Spread-adjusted QWK ± SD | Adjusted MAE |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.613 ± 0.140 | 1.850 | 0.638 ± 0.139 | 1.979 |
| 25 | 0.663 ± 0.050 | 1.717 | 0.687 ± 0.035 | 1.824 |
| 50 | 0.678 ± 0.030 | 1.659 | 0.700 ± 0.015 | 1.773 |
| 100 | 0.687 ± 0.016 | 1.635 | 0.706 ± 0.008 | 1.754 |

The adjusted version expands predictions around the support mean by the ratio of human to fitted score SD, clipped to 1–1.6. We added the plain control after inspecting the adjusted results. This comparison is exploratory. At 100 labels the adjusted model reduced high-score underprediction from 3.36 to 2.73 points but increased overall MAE. Neither method reached 0.80 QWK. See [full results](../reports/adaptation.json) for the v8-only and local-only controls.

## Reproduction

Start at the repository root. Follow the [README](../README.md) to download the pinned data and train the local model. The original bootstrap comparison also requires the cycling API evaluation and its v8 scores. Use Python 3.12 or newer and uv.

The following steps use local scoring and download the English NLTK tagger. The tagger is a separate dependency, excluded from this repository.

```sh
run_python() { uv run --with-requirements requirements.txt python "$@"; }
run_python -m nltk.downloader -d data/nltk averaged_perceptron_tagger_eng
run_python src/style.py
run_python src/cross_prompt.py prepare
run_python src/cross_prompt.py fresh
```

The next block sends question and essay text to DeepSeek for up to **3,000 paid requests** on a new checkout, in addition to the original cycling benchmark. Supply DEEPSEEK_API_KEY locally. Reuse completed output directories to avoid paying for the same samples again.

```sh
run_python src/evaluate.py data/graduation.csv --prompt prompts/system_prompt_v2.txt --output results/baseline/graduation
run_python src/evaluate.py data/fresh.csv --prompt prompts/system_prompt_v2.txt --output results/fresh/v2
run_python src/evaluate.py data/fresh.csv --prompt prompts/neutral.txt --output results/fresh/neutral
```

Finally, generate the aggregate reports offline. These commands replace the local report files. API outputs can change across runs.

```sh
run_python src/cross_prompt.py test
run_python src/transfer_report.py
run_python src/experiments.py
```
