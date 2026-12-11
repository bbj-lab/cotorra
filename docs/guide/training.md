---
description:
    Fit a causal language model to predict the next token in each subject's
    timeline with cotorra train, or search its hyperparameters first with cotorra
    tune.
---

# Training

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra train`
>
> Reads the tokenized timelines in the processed data directory `-p` and writes
> the model, `mdl-<run_name>/`, to `-o` (see the
> [CLI reference](../api/cli.md#cotorra-train) for every option):
>
> ```sh
> cotorra train -p processed/ -o output/
> ```
>
> [`cotorra tune`](../api/cli.md#cotorra-tune) runs the same way, searching for
> hyperparameters first. The shipped config is written for a GPU and needs
> Hugging Face and Weights & Biases logins; the
> [MIMIC-IV demo](../recipes/mimic-iv-demo.md#2-train-a-small-model) fits it to a
> laptop.
<!-- prettier-ignore-end -->

The trainer consumes the tokenized timelines and fits a causal language model to
predict the next token in each subject's timeline. It:

1. Builds a next-token-prediction dataset from `tokens_times.parquet` and the
   subject splits, packing the records into fixed-length rows, optionally whole
   and each attending only to itself, or giving each record a row of its own.
2. Initializes a HuggingFace causal LM from a preset (or a custom architecture
   config).
3. Optionally applies custom losses that teach the ordering of quantile bins or
   emphasize tokens of clinical interest.
4. Optionally uses time-aware rotary position embeddings so that position ids
   reflect elapsed time rather than token index.
5. Optionally trains secondary heads alongside next-token prediction: time to
   event, time to next token, and discharge disposition, in any combination.
6. Trains the model — optionally with hyperparameter tuning (`cotorra tune`) —
   and saves it.

Training is driven by a YAML config (the package ships a default; see
[`./src/cotorra/config/training.yaml`](https://github.com/bbj-lab/cotorra/blob/main/src/cotorra/config/training.yaml))
that specifies:

- **model**:
    - **model_name**: Name or path of the HuggingFace model (e.g.,
      `meta-llama/Llama-3.2-1B`).
    - **model_args**: Model architecture parameters passed directly to
      HuggingFace's
      [`AutoConfig`](https://huggingface.co/docs/transformers/en/model_doc/auto).

    _Note: The bundled config defines reusable model presets under
    `model_presets`._

- **max_seq_len**: Maximum sequence length for model input.
- **n_epochs**: Number of epochs (handled in the dataloader, not the trainer).
- **packing** _(optional)_: How training records are packed into rows of
  `max_seq_len` tokens: `concat` (default) joins them end to end, `bfd` packs
  them whole, padding the room left over, and `pad` gives each a row of its own,
  padding each batch to its longest row. See [Packing records](packing.md).
- **tokens_per_batch** _(optional)_: With `packing: pad`, the most tokens a batch
  holds, padding included (default: the batch size × `max_seq_len`). See
  [A record to a row](packing.md#a-record-to-a-row).
- **doc_masking** _(optional)_: With `packing: bfd`, keeps each packed record
  from attending to the others in its row (default: `false`). See
  [Packing records](packing.md).
- **attn_implementation** _(optional)_: The attention implementation the model is
  built with, e.g. `sdpa`, `eager` or, with
  [flash-attn](https://github.com/Dao-AILab/flash-attention) installed,
  `flash_attention_2` (default: transformers' own choice, usually `sdpa`).
- **run_name**: Name for the current run, and for the model saved,
  `mdl-<run_name>/`. The bundled config's `wandb.run_name` and
  `training_args.run_name` are `${run_name}`, so they follow it.
- **tokens_of_interest**: List of special tokens to upweight during training,
  which the bundled config's `balanced_toi_loss.tokens_of_interest` follows
  (`${tokens_of_interest}`). Supports patterns specified with fnmatch.
- **wandb**:
    - **project**: Weights & Biases project name for experiment tracking.
    - **run_name**: Name for the Weights & Biases run, used only when
      `training_args.run_name` is unset, since Hugging Face passes that one to
      W&B instead (the bundled config sets both to `${run_name}`). A config
      without a top-level `run_name` names the model by it.
- **custom_loss**: Boolean flag to enable custom loss functions, the two terms
  below (default: `false`; the bundled config uses `true`).
- **quantile_token_loss** _(optional)_: Teaches the model that a code's quantile
  bins are ordered. Cross-entropy alone counts predicting `Q9` for a true `Q3` as
  no worse than predicting `Q4`. For each quantile token, this adds the squared
  error between the bin the model expects (the probability-weighted midpoint of
  the code's bins on a 0–1 quantile scale) and the bin that came, averaged over
  quantile tokens. It only moves probability among a code's bins, never making
  the code itself likelier, and like cross-entropy it's minimized by the true
  probabilities. Works with fused (`LAB//sodium_Q3`) and unfused (`LAB//sodium`
  then `Q3`) tokenizations.
    - **qt_weight**: Weight on the term (the bundled config uses `50.0`).
- **balanced_toi_loss** _(optional)_: Upweights getting specific tokens of
  clinical interest right, by adding a binary cross-entropy term on whether the
  next token is one of them (scored with the total probability the model puts on
  them). Like cross-entropy, it's minimized by the true probabilities, so it
  doesn't make those tokens likelier.
    - **tokens_of_interest**: List of token labels in the set (the bundled
      config: `${tokens_of_interest}`). Supports patterns specified with fnmatch.
    - **bce_weight**: Weight multiplier for the term (default: `1.0`; the bundled
      config uses `20.0`).

    _Note:_ it replaces `label_weighted_loss`, which is deprecated: configs using
    it still train as before, but with a warning, since weighting the
    cross-entropy by its target makes the model predict those tokens more often.

- **tte_objective** _(optional)_: Trains a time-to-event (TTE) head that
  predicts, at each token, the log1p-hours remaining until the end of the record
  (a token recorded after the end time counts as 0 hours remaining). Requires an
  `hours_to_end_time` column in `tokens_times.parquet`. See
  [Training secondary heads](secondary-heads.md).
    - **weight**: Weight on the term (default: `1.0`).
    - **per_record**: Weights each record alike, rather than each token (default:
      `false`). Unweighted, every token's error counts the same, so a record
      counts in proportion to its length. With `true`, each of a record's `n`
      tokens is weighted by `mean / n`, where `mean` is the average `n` across
      that split's records. Every record then counts the same however long it
      runs, and the loss stays on its usual scale, since the weights average 1
      over each split's tokens. A short record's tokens each weigh more. The
      tuning split is weighted the same way, so in `eval_loss`, which
      `cotorra tune` minimizes, the term averages over records as well.
- **tnt_objective** _(optional)_: Trains a time-to-next-token (TNT) head that
  predicts, at each token, the log1p-hours until the next token, making the model
  a marked point process. Its target is derived from `times`, and a record's last
  token is left out. See [Training secondary heads](secondary-heads.md).
    - **weight**: Weight on the term (default: `1.0`).
    - **mixture_components** _(optional)_: Makes the head predict a distribution
      rather than a single value: the chance that the next token shares this
      one's timestamp, plus a mixture of this many log-normals (at least 1) over
      the positive gap, conditioned on which token comes next and trained by
      likelihood. Needed to sample realistic times. Left unset, the head predicts
      log1p-hours by squared error.
- **disposition_objective** _(optional)_: Trains a supervised head that predicts,
  at each token, the record's discharge disposition, read off its `DSCG//*`
  token, by cross-entropy. See [Training secondary heads](secondary-heads.md).
    - **weight**: Weight on the term (default: `1.0`).
    - **classes**: The dispositions to predict among, as token labels or fnmatch
      patterns (default: `["DSCG//*"]`). A record whose disposition matches none
      of them isn't scored.
    - **per_record**: Weights each record alike, rather than each token (default:
      `false`), as for `tte_objective`. The head is scored on the tokens before a
      record's disposition token, so unweighted, a record counts in proportion to
      how many there are. With `true`, each of them is weighted by `mean / n`,
      `n` counting them and `mean` averaging `n` across that split's scored
      records.
- **time_based_rope** _(optional)_: Enables time-aware rotary position
  embeddings.
    - **sec_per_pos_id**: Number of seconds represented by one position id
      increment.

    _Note:_ SGLang (behind `generative-score`) and vLLM number positions by token
    index and can't take time-based ones, so they run a model trained with this
    on positions it never saw.

- **training_args**: Arguments passed to HuggingFace's
  [`TrainingArguments`](https://huggingface.co/docs/transformers/en/main_classes/trainer#transformers.TrainingArguments).

    _Note:_ Don't set `label_smoothing_factor`. HuggingFace smooths only its own
    loss, so with `custom_loss: true` the setting does nothing, and cotorra
    warns. With `custom_loss: false` and a secondary head, HuggingFace would drop
    the heads' terms and score each token against itself, so cotorra refuses it.
    Only a model without heads, on `custom_loss: false`, is smoothed as intended.

- **tuning_args**: Arguments passed to HuggingFace's
  [`hyperparameter_search`](https://huggingface.co/docs/transformers/hpo_train?backends=Optuna)
  when `cotorra tune` is called. Keys not described below reach Optuna as they
  are, such as `timeout` for `study.optimize`, or `storage`, `study_name`, and
  `load_if_exists` for `optuna.create_study`.
    - **hp_space**: The search space, a block per `training_args` field to tune.
      Its `type` (`float`, `int` or `categorical`) picks Optuna's
      `trial.suggest_<type>`, and its other keys are that method's arguments
      (`low`, `high`, `step`, `log`; `choices` for `categorical`). Without it,
      the search covers `learning_rate` (1e-4 to 5e-4, log-scaled) and
      `gradient_accumulation_steps` (1 to 3).
    - **sampler** _(optional)_: The sampler that picks each trial's
      hyperparameters, in place of Optuna's default, `TPESampler`. Its `type`
      names a class of
      [`optuna.samplers`](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html),
      and its other keys are that class's arguments. A `GridSampler`'s
      `search_space` lists the values to try for each field `hp_space` names, and
      the search ends once it has tried every combination.
    - **pruner** _(optional)_: The pruner that stops unpromising trials early, in
      place of Optuna's default, `MedianPruner`, named by a class of
      [`optuna.pruners`](https://optuna.readthedocs.io/en/stable/reference/pruners.html)
      as `sampler` is. A trial reports its eval loss at each evaluation, as step
      1, 2, and so on, so a pruner's steps (`n_warmup_steps`, `min_resource`)
      count evaluations: tenths of training under the shipped `eval_steps: 0.1`,
      or epochs under `eval_strategy: epoch`. Trials aren't pruned across
      processes (see [Across GPUs](#across-gpus)).
    - **prune_warmup_evals** _(optional)_: Stands for
      `pruner: {type: MedianPruner, n_warmup_steps: <n>}`, Optuna's default
      pruner, which then never prunes a trial before its `n`th evaluation. It
      can't be combined with `pruner`.

    A key of `sampler` or `pruner` holding a block with a `type` of its own is
    built likewise, as `PatientPruner`'s `wrapped_pruner` is below. This seeds
    the default sampler, and lets the median pruner stop a trial only once the
    trial's eval loss has stopped improving:

    ```yaml
    tuning_args:
        sampler:
            type: TPESampler
            seed: !!int 42
        pruner:
            type: PatientPruner
            patience: !!int 2
            wrapped_pruner:
                type: MedianPruner
    ```

- **prune_trial_checkpoints** _(optional)_: Deletes each trial's checkpoints
  (`run-*/checkpoint-*` under `--output-home`) as the trial ends, when
  `cotorra tune` is called (default: `false`). The model it saves is trained
  afresh after the search, so nothing it needs is lost, only disk space saved.

## Model presets

We offer the following presets:

| designator     | base model                | # params w/ ~1340-token vocab |
| -------------- | ------------------------- | ----------------------------- |
| `llama_32`     | `meta-llama/Llama-3.2-1B` | ~76.9M                        |
| `llama_32_mid` | `meta-llama/Llama-3.2-1B` | ~8.2M                         |
| `qwen_3`       | `Qwen/Qwen3-1.7B-Base`    | ~74.1M                        |
| `qwen_3_mid`   | `Qwen/Qwen3-1.7B-Base`    | ~8.4M                         |
| `gemma_3`      | `google/gemma-3-1b-pt`    | ~75.7M                        |
| `gemma_3_mid`  | `google/gemma-3-1b-pt`    | ~7.8M                         |

Use the `model` key to select one of these presets and then override any
individual `model_args` entries as needed.

<!-- prettier-ignore-start -->
> [!TIP]
> Training supports the `--resume-from-checkpoint` (`-r`) flag. When set,
> `cotorra train` will attempt to resume from the latest HuggingFace checkpoint
> saved under `--output-home`. If no checkpoint is found (or resumption fails),
> it automatically falls back to training from scratch — so the flag is safe to
> pass unconditionally in scripts. Use `save_steps` in `training_args` in the
> [training.yaml](https://github.com/bbj-lab/cotorra/blob/main/src/cotorra/config/training.yaml) file to control the frequency
> of checkpointing.
<!-- prettier-ignore-end -->

## Across GPUs

One process that sees several GPUs trains on them all with `nn.DataParallel`. For
a process per GPU, launch `cotorra train` or `cotorra tune` with `torchrun` (or
`accelerate launch`):

```sh
torchrun --nproc_per_node 4 --no-python cotorra train -p processed/ -o output/
```

The first process builds the loader's split caches and the datasets while the
others wait, and it alone saves the model and its configuration. With
`training_args.save_on_each_node: true`, for nodes that share no filesystem, the
first process on each node does both. `cotorra tune` runs its Optuna study in the
first process, and every process trains each trial. Trials aren't pruned across
processes, so each one runs to the end. A study that ends before `n_trials` (a
`GridSampler` with fewer points, or a `timeout`) ends the search in every
process. `packing: pad` doesn't yet train across processes (see
[Packing records](packing.md)).

## Outputs

- `mdl-<run_name>/` — the trained model, saved under `--output-home` in
  HuggingFace format (via `save_pretrained`), ready to be passed as
  `--model-home` to `extract` and the scoring commands.
- `mdl-<run_name>-training.yaml` — the resolved training configuration used for
  the run. `cotorra tune` instead writes the configuration it was given,
  resolved, as `mdl-<run_name>-tuning.yaml`.
