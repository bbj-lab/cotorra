---
description:
    Score the same outcomes with no model, for a model's scores to be set
    against, from bags of past tokens, tsfresh features, or the LightGBM-EHR
    baseline.
---

# Baseline scoring

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra baseline-score`
>
> Reads the inference tables in the processed data directory `-p` (and, for
> `--baseline tsfresh` or `lightgbm-ehr`, its `meds.parquet`) and writes the
> scores there, or to `-o` if given; it needs no model (see the
> [CLI reference](../../api/cli.md#cotorra-baseline-score) for every option):
>
> ```sh
> cotorra baseline-score -p processed/
> cotorra baseline-score -p processed/ --baseline tsfresh
> cotorra baseline-score -p processed/ --baseline lightgbm-ehr
> ```
<!-- prettier-ignore-end -->

**Baseline scoring** (`cotorra baseline-score`) scores the same outcomes with no
trained model, for a model's scores to be set against. It fits an estimator on
features of each timeline's past alone, over the train split's timelines whose
past doesn't already hold the outcome (as `rep-based-score` does, scoring NaN an
outcome those rows give one class, or that every held-out row's past already
holds), and scores the held-out split's. `--baseline` picks the features:

- `counts` or `one-hot`: a bag of the tokens in each timeline's `tokens_past`,
  how many times each token of the vocabulary appears there or whether it does at
  all, keeping none of their order or timing.
- `tsfresh`: [tsfresh](https://tsfresh.readthedocs.io)'s minimal features of the
  timeline's rows of cocoa's `meds.parquet` up to the time of the last token in
  its `tokens_past` (where the threshold is a time, the rows that past was
  tokenized from). For each code with a value in the train split's pasts, these
  are ten statistics of its values (their count, sum, mean, median, standard
  deviation, variance, root mean square, maximum, largest magnitude and minimum);
  for every other code (an order, a device, a transfer, a demographic, an
  assessment's text result, fused to its code as cocoa's tokenizer fuses them),
  how many times it comes up. A code a past lacks is missing.
- `lightgbm-ehr`: the LightGBM baseline of Steinberg, Ahmed & Wornow,[^1]
  reimplemented from its documented protocol on the same `meds.parquet` rows and
  codes as `tsfresh`. Each code with a value gets ten statistics (count, mean,
  standard deviation, minimum, maximum, median, latest value, latest minus first,
  and hours before the threshold of its first and last rows), every other code
  three (count, and those two times), after four totals of the past (rows, codes,
  distinct times, and hours from its first row or token to the threshold). The
  `summary` representation takes them over the whole past; `visit_halves` also
  over its earlier and recent parts, split half the train split's median window
  before the threshold. For each outcome, 50 random draws (seed 0, each
  representation first) of a representation and LightGBM's parameters are fit on
  the train split and stopped early (100 rounds, of up to 5,000) on the tuning
  split's AUROC; the held-out scores average, on the logit scale, the best five
  trials of the best trial's representation. It always fits LightGBM, so takes no
  `--estimator`, and `--n-jobs` sets LightGBM's threads: all of them by default,
  as with 0, where tsfresh's 0 means none but the one process.

`--estimator` picks LightGBM (the default) or XGBoost, set as for
`rep-based-score`, or logistic regression, which scales each feature by its
largest magnitude in the training rows (filling a missing tsfresh feature with 0
beside an indicator of its absence): fit on unscaled counts, which run into the
hundreds, it does far worse. `--training-home` fits on another directory's train
and tuning splits, as for `rep-based-score` (see
[Transfer](rep-based.md#transfer)); for a bag of tokens, both directories must be
tokenized by one tokenizer (as in the
[transfer-learning recipe](../../recipes/transfer-learning.md)), since a column
stands for a token id. Of `scoring.yaml`, it reads only the outcomes to score
(see [Configuration](index.md#configuration)).

tsfresh extracts its features in `--n-jobs` processes, half the CPUs by default.
Where Python spawns them (macOS, and Linux from Python 3.14), each imports
cotorra again as it starts, which takes a few seconds, so on a small dataset
`--n-jobs 0`, extracting in the one process, can finish sooner. From Python
(`TsfreshScorer(n_jobs=...)`), they import the calling script again too, which so
has to keep its work under `if __name__ == "__main__":`.

Extracting takes hours on a full dataset, so `--features-home <dir>` keeps the
features: the first run extracts them and saves them to `<dir>`, and a later run
given the same directory reads them back instead, to fit another `--estimator` or
score other outcomes. They're read only if extracted from the same inputs: the
same cotorra and tsfresh versions, and each split's inference table and
`meds.parquet` (from `--processed-data-home`, or `--training-home` for train and
tuning) unchanged in size and modification time. Otherwise the run says which
changed, extracts again, and saves over them. A copy kept with its times
(`cp -p`, `rsync -a`) still matches. The features are a row per timeline, so keep
`<dir>` wherever the data may go.

## Outputs

- `scores-bag-of-tokens-<featurization>-<estimator>.parquet` — held-out scores
  from `--baseline counts` or `one-hot`, with a `<TOKEN>_counts_score` or
  `<TOKEN>_one-hot_score` column for each target token.
- `scores-tsfresh-<estimator>.parquet` — held-out scores from
  `--baseline tsfresh`, with a `<TOKEN>_tsfresh_score` column for each target
  token.
- `scores-lightgbm-ehr-lightGBM.parquet` — held-out scores from
  `--baseline lightgbm-ehr`, with a `<TOKEN>_lightgbm_ehr_score` column for each
  target token, and beside it `scores-lightgbm-ehr-lightGBM.trials.json`, each
  outcome's trials (representation, parameters, tuning AUROC, rounds) and which
  were averaged, and `scores-lightgbm-ehr-lightGBM.models/<TOKEN>/` (the token
  percent-encoded, as Python's `urllib.parse.quote(token, safe="")` gives it, so
  that no two outcomes share one: `DSCG%2F%2Fexpired/`), the ensemble itself:
  each member's LightGBM model, best first (`member_<k>.txt`, its features
  named), and `ensemble.json`, what builds their features (representation, kinds
  of code, the split of a past). Read one back with
  [`ehr_lightgbm.load_ensemble`](../../api/scoring.md#load_ensemble), and score
  with [`ehr_lightgbm.predict`](../../api/scoring.md#predict) (see the
  [example](../../api/scoring.md#lightgbmehrscorer)).
- `tsfresh-<split>.parquet` and `tsfresh.json` in `--features-home`, if given —
  each split's features, a row for each row of its inference table and a column
  for each feature, and the manifest of their names and what they were extracted
  from.

[^1]:
    Steinberg, E., Ahmed, H., & Wornow, M. (2026). A simple LightGBM baseline
    beats most deep learning methods for structured EHR prediction. _Mach. Learn.
    Health (to appear)_. <https://openreview.net/forum?id=aC4vidBsiC>
