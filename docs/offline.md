# Can a local grader find high-scoring essays?

On 2,000 new graduation essays, the cycling word and character model gave **none of the 110 human high scorers** a score of 15 or above. Its predictions averaged 1.51 points below human scores. Their standard deviation was 1.48, compared with 2.98 for human scores. The narrow range and downward shift help explain the missed threshold. This is a descriptive comparison, not a causal decomposition.

## Local adaptation

The support pool consists of graduation positions 1–1,000 in the [original ordering](transfer.md). Positions 1,001–2,000 were excluded. The fixed evaluation set covers positions 2,001–4,000. For each of 100 seeded permutations, we drew nested support samples of 10, 25, 50, 100, 250 and 500 labels. No evaluation labels enter fitting.

We combined two frozen scores from cycling, one from the word and character model and one from the writing feature model. We fitted dual ridge regression with penalty 4 on centered scores divided by two. A second variant added four times the centered cosine kernel of hashed binary character 3–5 grams. A third variant recentered predictions on the support mean and multiplied deviations by the support-label to predicted SD ratio, clipped to [1, 1.5]. This last variant requires a batch of unlabeled predictions and depends on its composition.

| Model | Labels | QWK | MAE | Mean error above or at 15 | High-score recall |
|---|---:|---:|---:|---:|---:|
| Frozen word and character | 0 | 0.404 | 2.303 | −5.55 | 0% |
| Frozen writing features | 0 | 0.642 | 1.701 | −2.95 | 3.6% |
| Two scores | 500 | 0.660 | 1.681 | −2.99 | 4.8% |
| Two scores + text | 100 | 0.664 | 1.664 | −2.97 | 5.0% |
| Two scores + text | 500 | 0.698 | 1.599 | −2.71 | 8.2% |
| Same, batch adjusted | 500 | 0.726 | 1.741 | −1.74 | 36.0% |

Error is prediction minus human score. Scores are rounded to half points and clipped to 0–20. Adjusting the batch also increased the false-positive rate among the other 1,890 essays from 0.5% to 3.7%. The [aggregate report](../reports/offline.json) includes variation across support draws, not uncertainty from sampling a new test set.

## A 200-essay review budget

As an exploratory analysis after scoring, we ranked the 2,000 essays by unrounded prediction, breaking ties by the existing hash order. Reviewing the top 200 found 54 of the 110 high scorers using frozen writing features alone. The text kernel with 500 labels found about 56 on average. Random review would find 11 in expectation. Batch adjustment cannot change this ranking. Even the adapted shortlist misses about half of the high scorers, so it should not decide grades or eligibility.

## Reproduction

Follow the [local training instructions](../README.md) and install the NLTK tagger as in [transfer](transfer.md). These steps make no LLM calls and do not need the earlier API output files.

```sh
uv run --with-requirements requirements.txt python src/offline_features.py
uv run --with-requirements requirements.txt python src/offline.py
```
