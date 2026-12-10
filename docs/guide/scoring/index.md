---
description:
    Three ways to score outcomes on held-out timelines, from extracted
    representations, sampled trajectories, or a supervised head, and model-free
    baselines.
---

# Scoring

Scoring produces a score for each outcome of interest on the held-out split.
Three approaches read it off a trained model, and baselines that need no model
give those scores something to be set against:

| Approach                                                  | Run                                                    | Needs                                                           | Scores in                                                             |
| --------------------------------------------------------- | ------------------------------------------------------ | --------------------------------------------------------------- | --------------------------------------------------------------------- |
| [Representation-based](rep-based.md)                      | `cotorra extract`, then `rep-based-score`              | a trained model                                                 | `scores-rep-based-…`                                                  |
| [Generative](generative.md)                               | `cotorra generative-score`                             | a trained model, and the `gen` extra (Linux, an NVIDIA GPU)     | `scores-generative-…`                                                 |
| [Supervised training heads](supervised-training-heads.md) | `cotorra train` with a head, then `extract -d` or `-t` | a model trained with a supervised head                          | `features-held_out-…`                                                 |
| [Baselines](baselines.md)                                 | `cotorra baseline-score`                               | no model (cocoa's `meds.parquet`, for tsfresh and LightGBM-EHR) | `scores-bag-of-tokens-…`, `scores-tsfresh-…`, `scores-lightgbm-ehr-…` |

- **Representation-based scoring** fits a lightweight estimator on the hidden
  states a trained model extracts.
- **Generative scoring** Monte Carlo samples future trajectories from the model
  and counts how often each outcome comes up.
- **Scoring via supervised training heads** trains a head beside the
  language-modelling head to predict an outcome directly, and reads the scores
  off it.
- **Baselines** fit the same estimators on features of the timelines alone: a bag
  of their tokens, or statistics of their raw rows, tsfresh's or those of the
  LightGBM-EHR baseline, which searches LightGBM's parameters for each outcome.

<figure markdown="span">
  ![Three panels. Representation-based: the model represents the training and tuning timelines, a classifier for each outcome is fit on those representations, and each classifier predicts its outcome from a held-out timeline's representation. Generative: the model samples N continuations of a held-out timeline, and an outcome's score is the fraction of them it appears in. Supervised training heads: a model with discharge, time-to-event, and next-token heads trains on the training and tuning timelines, then predicts a held-out timeline's discharge and time to event.](../../img/scoring-approaches.svg)
  <figcaption>The three approaches that score with a trained model:
  representation-based (top), generative (middle), and supervised training heads
  (bottom). Click to enlarge.</figcaption>
</figure>

Each scores an outcome only on the held-out timelines whose past doesn't already
hold it (`<TOKEN>_past` false in `held_out_for_inference.parquet`), against
whether it comes in their future (`<TOKEN>_future`); the representation-based and
baseline estimators are fit on the train split's timelines chosen the same way.
With `--verbose`, each scoring command logs bootstrapped 95% intervals for every
outcome's ROC AUC, PR AUC, and Brier score over those timelines;
[Scoring via supervised training heads](supervised-training-heads.md) shows how
to compute the same for a head's predictions.

## Configuration

Representation-based, generative, and baseline scoring are all driven by a YAML
config (the package ships a default; see
[`./src/cotorra/config/scoring.yaml`](https://github.com/bbj-lab/cotorra/blob/main/src/cotorra/config/scoring.yaml)),
passed with `--scoring-config`; scoring via supervised training heads reads none.
For all three, it specifies:

- **tokens_of_interest**: List of token-based outcomes of interest. Supports
  patterns specified with fnmatch.
- **score.target_tokens**: Token-based outcomes of interest to score (the bundled
  config: `${tokens_of_interest}`). Supports patterns specified with fnmatch.
  Every matching vocabulary token becomes an outcome, labeled by a `<TOKEN>_past`
  and a `<TOKEN>_future` column in the inference tables, which cocoa's `winnow`
  writes for its `outcome_tokens`. Representation-based and baseline scoring skip
  an outcome, with a warning, when any split's table lacks either column.
  Generative scoring scores it for every held-out row, since it can't tell whose
  past holds it, and `--verbose` passes over it.

The rest of the `score` block, and the `generation`, `engine`, and
`prompt_overflow` keys, are generative scoring's alone; see
[Generative scoring](generative.md#configuration).
