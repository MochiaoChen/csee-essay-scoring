# Does the loss explain high-score underprediction?

Changing the linear scoring objective alone did little for agreement. On the [same 2,552 essays](minilm.md), the paired 95% bootstrap intervals for the QWK changes against squared error included zero for both ordinal regression (−0.0040 to 0.0033) and pairwise ranking (−0.0035 to 0.0075).

| Objective | QWK | MAE | Bias for human scores ≥15 | Recall ≥15 | False positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Squared error | 0.6755 | 1.668 | −2.96 | 3.2% | 0.3% |
| Ordinal | 0.6753 | 1.660 | −3.06 | 1.3% | 0.0% |
| Pairwise | 0.6774 | 1.729 | −2.65 | 9.6% | 1.1% |
| Squared error with spread adjustment | 0.7043 | 1.764 | −2.15 | 25.0% | 2.5% |
| Ordinal with spread adjustment | 0.7031 | 1.776 | −2.29 | 18.6% | 1.9% |
| Pairwise with spread adjustment | 0.6875 | 1.822 | −2.20 | 24.4% | 2.8% |

The spread control moved 39 of 156 high-scoring essays to or above 15 for squared error, up from 5. It also raised false positives from 7 to 61. It preserves the unrounded ordering, so it cannot improve the top-255 review shortlist.

## Method

All scoring heads use frozen MiniLM embeddings, a cycling-trained embedding score and writing features. Only the scoring head is fitted on the same 500 graduation labels. No encoder weights change. Ordinal regression fits 40 cumulative logistic thresholds with shared slopes and sums their probabilities in half-point units. Pairwise logistic loss uses every unequal-score pair, then fits a linear score conversion on the training rows.

We first used penalty 4. After inspecting those results, we added a five-fold support-only control selecting among 0.04, 0.4, 4 and 40 by rounded out-of-fold QWK. The table uses the selected values (4, 0.4 and 0.4 respectively). The spread control aligns the out-of-fold prediction mean and standard deviation with those of support labels, then applies that affine map to test predictions. No test labels determine the transformation. The reused evaluation set and single support sample limit generalization. Bootstrap intervals cover test-essay sampling only.

Run `python src/objectives.py` after the [MiniLM setup](minilm.md) with the first adapter prediction file, embeddings and writing scores present. See [all variants](../reports/objectives.json) and [support scores](../reports/objectives_cv.json). Suffixes `_cv` and `_spread` denote penalty selection and spread adjustment. All reported differences use unadjusted squared error as the reference.
