# Does scoring each trait improve the total?

The CSEE total is the sum of content, language and structure. We checked all 13,270 rows and found zero discrepancies. The [released data](https://huggingface.co/datasets/Xiaochr/Chinese-Student-English-Essay) contain one score vector per essay without separate marks from individual raters. Inter-rater agreement therefore cannot be calculated from this CSV.

## ID audit

Within each prompt, essay_id is unique. Across prompts, 6,309 IDs recur. Among the 6,301 shared IDs retained after normalized text deduplication, the two task totals have Pearson correlation 0.542. These are different texts. The field does not establish author identity, and cross-task correlation cannot estimate agreement between graders.

Of the 2,552 graduation test IDs, 1,986 occur in the cycling training split. Earlier comparisons held out normalized texts. They should not be treated as confirmed author-disjoint tests. We repeated training after removing those cycling rows and compared with one random subset of the same size.

## Results

| Cycling training set | Total-only QWK | Auxiliary QWK | Total-only MAE | Auxiliary MAE |
| --- | ---: | ---: | ---: | ---: |
| Original 5,407 | 0.6172 | 0.6149 | 1.800 | 1.806 |
| Random 3,421 | 0.6122 | 0.6095 | 1.798 | 1.799 |
| Exclude matching IDs, 3,421 | 0.6125 | 0.6109 | 1.800 | 1.795 |

Each entry uses the mean prediction of five seeds before rounding. On the ID-filtered split, the paired 95% bootstrap interval for the auxiliary QWK change was −0.0051 to +0.0018. These runs show no clear benefit to total agreement. Score differences between the two equally sized training sets were small for this head. This check does not validate other architectures.

## Controls and reproduction

With identical features, training rows and penalty, Ridge is linear in its targets. Summing three predictions before clipping or rounding reproduces the total prediction to numerical precision. To allow auxiliary supervision to change representations, both neural heads use the same frozen MiniLM vectors, 128 hidden units and three outputs. The baseline minimizes squared error of the sum. The auxiliary version adds the sum of squared trait errors. Both train for ten epochs on cycling and ten on the same 500 graduation labels. The evaluation set has been reused across experiments.

After the [MiniLM setup](minilm.md), run `python src/multitask.py`. See [aggregate results](../reports/multitask.json) for individual seeds, unrounded trait MAE and intervals.
