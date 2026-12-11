---
description:
    Reference for Trainer, which builds a causal language model from the training
    config and trains it, and Tuner, which searches its hyperparameters with
    Optuna.
---

# Training

The training stage fits a fresh causal language model on tokenized timelines.
Both trainers read a `training.yaml` configuration, pull the training and
validation splits out of the processed data, and wrap HuggingFace's `Trainer` so
that sequences of event tokens are modeled autoregressively (each token predicts
the next). Time-aware position ids for [time-based RoPE](../guide/training.md)
and a custom loss are wired in when the configuration requests them. On
completion the model weights and the exact configuration used are written to
`output_home`.

## `Trainer`

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra train`
>
> Runs the trainer from the command line, reading the tokenized timelines in the
> processed data directory `-p` and writing the model, `mdl-<run_name>/`, to `-o`
> (see the [CLI reference](cli.md#cotorra-train) for every option):
>
> ```sh
> cotorra train -p processed/ -o output/
> ```
<!-- prettier-ignore-end -->

The workhorse. `Trainer` builds a model _from scratch_ from a HuggingFace
architecture preset (its vocabulary, `BOS`, and `EOS` come from
`tokenizer.yaml`), packs the training and tuning splits into fixed-length
sequences, and runs standard next-token training. Its collate function ties
`labels` to `input_ids` for causal language modeling and, when time-based RoPE is
configured, derives per-token `position_ids` from elapsed time. Runs are tracked
in Weights & Biases, and `train()` can resume from the latest checkpoint.

::: cotorra.trainer.Trainer

## `Tuner`

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra tune`
>
> Runs the tuner from the command line, with the options of `cotorra train`
> except `--resume-from-checkpoint` (see the [CLI reference](cli.md#cotorra-tune)
> for every option):
>
> ```sh
> cotorra tune -p processed/ -o output/
> ```
<!-- prettier-ignore-end -->

`Tuner` extends [`Trainer`](#trainer) to run an [Optuna](https://optuna.org)
hyperparameter search (over the `training_args` fields `tuning_args.hp_space`
names, by default learning rate and gradient-accumulation steps) before the final
training run. Its sampler and pruner are Optuna's defaults unless
`tuning_args.sampler` or `tuning_args.pruner` names another (see the
[user guide](../guide/training.md)). The best trial's hyperparameters are copied
back onto the trainer, the model is retrained with them, and the weights and
configuration are saved as usual.

::: cotorra.tuner.Tuner
