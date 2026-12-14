---
description:
    Reference for the scorers, RepBasedScorer and its estimators,
    GenerativeScorer, and the BagOfTokensScorer, TsfreshScorer and
    LightGBMEHRScorer baselines.
---

# Scoring

Scoring turns a trained model into per-timeline outcome predictions on the
held-out split. Two approaches have scorers of their own, both driven by a
`scoring.yaml` configuration: representation-based scoring, which fits a
classifier on extracted features, and generation-based scoring, which lets the
model simulate the future directly. In each case the `target_tokens` glob
patterns in the configuration select which vocabulary tokens count as outcomes of
interest. A third, scoring via supervised training heads, has none: a head
trained beside the language-modelling head predicts the outcome, and the
[`Extractor`](extraction.md#extractor) reads its predictions off.

Against those predictions, Cotorra also scores [baselines](#baselinescorer) that
need no trained model: classifiers fit on features of the timelines alone, from
the same configuration. The [scoring guide](../guide/scoring/index.md) sets the
four side by side.

<!-- prettier-ignore-start -->
> [!WARNING] On a Mac
>
> LightGBM and XGBoost, the boosters that [`RepBasedScorer`](#repbasedscorer)
> and the [baselines](#baselinescorer) fit, look for Homebrew's OpenMP runtime,
> `libomp`, while PyTorch brings its own: without Homebrew's, importing
> `cotorra.scorer_rep_based` or `cotorra.baselines` (or `cotorra.boosters` and
> `cotorra.ehr_lightgbm`, which they build on) fails, and with it, a process
> holding both runtimes can crash. The `cotorra` command sees to this itself,
> starting again with PyTorch's runtime first on `DYLD_LIBRARY_PATH`. To import
> any of these modules in Python of your own, such as a notebook, set that before
> Python starts:
>
> ```sh
> export DYLD_LIBRARY_PATH="$(python -c 'import os, torch; print(os.path.dirname(torch.__file__))')/lib"
> ```
<!-- prettier-ignore-end -->

## `RepBasedScorer`

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra rep-based-score`
>
> Runs the scorer from the command line, on the features that `cotorra extract`
> wrote to the processed data directory `-p` for the model `-m`, and writes the
> scores there, or to `-o` if given (see the
> [CLI reference](cli.md#cotorra-rep-based-score) for every option):
>
> ```sh
> cotorra rep-based-score -p processed/ -m output/mdl-<run_name>
> ```
<!-- prettier-ignore-end -->

`RepBasedScorer` predicts outcomes from the representations dumped by the
[`Extractor`](extraction.md#extractor). It loads the extracted feature vectors
for the train, tuning, and held-out splits, fits a supervised classifier per
outcome token to predict whether that outcome occurs, and writes the held-out
predicted probabilities to a parquet file. The classifier family is chosen with
[`EstimatorType`](#estimatortype); it errors with a helpful message if the
features are missing, prompting you to run `cotorra extract` first.

::: cotorra.scorer_rep_based.RepBasedScorer

## `EstimatorType`

`EstimatorType` enumerates the classifier families available to
[`RepBasedScorer`](#repbasedscorer): k-nearest-neighbors, LightGBM (the default),
XGBoost, and several logistic-regression variants (plain, standardized/z-scored,
and cross-validated). It exists so the choice of estimator can be passed as a
plain string on the CLI or in configuration.

::: cotorra.scorer_rep_based.EstimatorType

## `GenerativeScorer`

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra generative-score`
>
> Runs the scorer from the command line, sampling from the model `-m` for each
> held-out timeline in the processed data directory `-p` and writing the scores
> there, or to `-o` if given; it needs the `gen` extra (see the
> [CLI reference](cli.md#cotorra-generative-score) for every option):
>
> ```sh
> cotorra generative-score -p processed/ -m output/mdl-<run_name>
> ```
<!-- prettier-ignore-end -->

`GenerativeScorer` predicts outcomes by _generating_ them. Using the
[`quick_sco_re`](https://pypi.org/project/quick-sco-re/) implementation of the
SCOPE and REACH algorithms, it autoregressively samples many possible
continuations of each timeline and estimates the probability that a target
outcome token occurs. For every outcome it reports three Monte-Carlo estimates —
a raw occurrence score (`mc`), a SCOPE score, and a REACH score — computed only
for subjects who have not already experienced the outcome. Generation runs
asynchronously in batches and the scores are written to a parquet file.

::: cotorra.scorer_generative.GenerativeScorer

## `BaselineScorer`

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra baseline-score`
>
> Runs a baseline from the command line, a
> [`BagOfTokensScorer`](#bagoftokensscorer) for `--baseline counts` (the default)
> or `one-hot`, a [`TsfreshScorer`](#tsfreshscorer) for `--baseline tsfresh`, or
> a [`LightGBMEHRScorer`](#lightgbmehrscorer) for `--baseline lightgbm-ehr`,
> on the processed data directory `-p`, and writes the scores there, or to `-o`
> if given (see the [CLI reference](cli.md#cotorra-baseline-score) for every
> option):
>
> ```sh
> cotorra baseline-score -p processed/
> cotorra baseline-score -p processed/ --baseline tsfresh
> cotorra baseline-score -p processed/ --baseline lightgbm-ehr
> ```
<!-- prettier-ignore-end -->

`BaselineScorer` holds what the baselines share, with each other and with
[`RepBasedScorer`](#repbasedscorer): the outcomes `target_tokens` names, the
train split's rows whose past doesn't already hold an outcome to fit on, the
held-out rows to score, the estimators (see
[`BaselineEstimator`](#baselineestimator)) with the tuning split for the boosters
to stop early on, transfer through `training_home`, and the scores' output. Each
baseline builds its own features, and prepares them for logistic regression.

::: cotorra.baselines.BaselineScorer

## `BagOfTokensScorer`

`BagOfTokensScorer` fits on a bag of the tokens before each timeline's threshold
(its `tokens_past`): how many times each token of the vocabulary appears there,
or whether it does at all (see [`Featurization`](#featurization)), as a sparse
matrix. Its logistic regression scales each token by its largest value in the
training rows. Transfer needs both directories tokenized by one tokenizer, which
it checks.

::: cotorra.baselines.BagOfTokensScorer

## `TsfreshScorer`

`TsfreshScorer` fits on [tsfresh](https://tsfresh.readthedocs.io)'s minimal
features of each timeline's rows of cocoa's `meds.parquet` up to its threshold
(see [`past_meds`](#past_meds)): ten statistics of the values of each code
measured in the train split's pasts, and how many times each other code comes up
(see [`tsfresh_points`](#tsfresh_points)). A code a past lacks is missing: the
boosters take it as missing, and its logistic regression fills it with 0 beside
an indicator of its absence, then scales each feature by its largest magnitude.

::: cotorra.baselines.TsfreshScorer

## `LightGBMEHRScorer`

`LightGBMEHRScorer` is the LightGBM baseline of Steinberg, Ahmed & Wornow,[^1]
reimplemented from its documented protocol (the
[original's code](https://github.com/KineticSystems/lightgbm-ehr-baseline)
carries no license, so none of it is copied) on the same past `meds.parquet` rows
and codes as [`TsfreshScorer`](#tsfreshscorer). [`ehr_events`](#ehr_events) reads
them into events timed back from the threshold, [`ehr_features`](#ehr_features)
summarizes each code over the whole past (`summary`) or its earlier and recent
parts too (`visit_halves`), and [`search`](#search) draws each outcome's
representation and LightGBM parameters at random, averaging the best five trials
on the logit scale ([`logit_mean`](#logit_mean)). Where the original keeps sparse
matrices, zero shifted out of the way of LightGBM's zero-as-missing, these are
dense, missing as a nan, which LightGBM reads alike. Its `save_all` saves each
outcome's ensemble beside the scores, which [`load_ensemble`](#load_ensemble)
reads back and [`predict`](#predict) scores with. Its `ensemble.json` holds what
builds the features the ensemble was fit on, so it scores other timelines (an
inference table, and the `meds.parquet` it was cut from) as it scored the
held-out split:

```python
import polars as pl

from cotorra import ehr_lightgbm
from cotorra.baselines import past_meds

boosters, meta = ehr_lightgbm.load_ensemble(
    "processed/scores-lightgbm-ehr-lightGBM.models/DSCG%2F%2Fexpired"
)
table = pl.scan_parquet("processed/held_out_for_inference.parquet")
past = past_meds(table, pl.scan_parquet("processed/meds.parquet"))
events, hours = ehr_lightgbm.ehr_events(table, past, meta["numeric"])
X, _ = ehr_lightgbm.ehr_features(
    events,
    hours,
    meta["numeric"],
    meta["occurrence"],
    meta["representation"],
    meta["split_hours"],
)
scores = ehr_lightgbm.predict(boosters, X)
```

`scores` has a score for every row, where the scores file leaves NaN for a row
whose past already holds the outcome.

::: cotorra.baselines.LightGBMEHRScorer

### `ehr_events`

::: cotorra.ehr_lightgbm.ehr_events

### `ehr_features`

::: cotorra.ehr_lightgbm.ehr_features

### `search`

::: cotorra.ehr_lightgbm.search

### `logit_mean`

::: cotorra.ehr_lightgbm.logit_mean

### `predict`

::: cotorra.ehr_lightgbm.predict

### `load_ensemble`

::: cotorra.ehr_lightgbm.load_ensemble

## `Baseline`

`Baseline` enumerates the baselines `cotorra baseline-score --baseline` offers:
`counts` and `one-hot`, the two featurizations of
[`BagOfTokensScorer`](#bagoftokensscorer), `tsfresh`, for
[`TsfreshScorer`](#tsfreshscorer), and `lightgbm-ehr`, for
[`LightGBMEHRScorer`](#lightgbmehrscorer). Each is also the method its score
columns are named for, `<TOKEN>_<baseline>_score`, but for `lightgbm-ehr`'s,
`<TOKEN>_lightgbm_ehr_score`.

::: cotorra.baselines.Baseline

## `Featurization`

`Featurization` enumerates the bags of tokens
[`BagOfTokensScorer`](#bagoftokensscorer) fits on: counts, or one-hot indicators.

::: cotorra.baselines.Featurization

## `BaselineEstimator`

`BaselineEstimator` enumerates the estimators the baselines fit: LightGBM (the
default), logistic regression, and XGBoost, under the names
[`EstimatorType`](#estimatortype) gives them.

::: cotorra.baselines.BaselineEstimator

## Booster defaults

[`RepBasedScorer`](#repbasedscorer) and the [baselines](#baselinescorer) build
LightGBM and XGBoost from [`lightgbm`](#lightgbm) and [`xgboost`](#xgboost): the
classification defaults that Holzmüller, Grinsztajn & Steinwart tuned across one
benchmark of tabular datasets and checked on another.[^2] When any of the tuning
split's rows is scored, they hand the booster's `fit`
[`fit_kwargs`](#fit_kwargs), so that it stops early on that split's log loss and
predicts from its best round; otherwise it fits all 1,000 rounds.
[`LightGBMEHRScorer`](#lightgbmehrscorer) searches LightGBM's parameters instead.

### `lightgbm`

::: cotorra.boosters.lightgbm

### `xgboost`

::: cotorra.boosters.xgboost

### `fit_kwargs`

::: cotorra.boosters.fit_kwargs

## Feature helpers

The functions the baselines build their features with.

### `bag_of_tokens`

::: cotorra.baselines.bag_of_tokens

### `past_meds`

::: cotorra.baselines.past_meds

### `tsfresh_points`

::: cotorra.baselines.tsfresh_points

### `tsfresh_features`

::: cotorra.baselines.tsfresh_features

[^1]:
    Steinberg, E., Ahmed, H., & Wornow, M. (2026). A simple LightGBM baseline
    beats most deep learning methods for structured EHR prediction. _Mach. Learn.
    Health (to appear)_. <https://openreview.net/forum?id=aC4vidBsiC>

[^2]:
    Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). Better by default:
    Strong pre-tuned MLPs and boosted trees on tabular data. _Adv. Neur. Inf.
    Process. Syst._, _37_, 26577–26658.
    <https://doi.org/10.48550/arXiv.2407.04491>
