---
description:
    The YAML config that drives each command, how to pass your own with -t, -e,
    or -s, and how to change single keys on the command line.
---

# Configuration

<!-- prettier-ignore-start -->
> [!EXAMPLE] `-t`, `-e`, `-s`, and overrides
>
> Give a command a config file of your own, in place of the shipped default, with
> `-t` for `train` and `tune`, `-e` for `extract`, or `-s` for the scorers, and
> change single keys by listing them after its options:
>
> ```sh
> cotorra train -p processed/ -o output/ -t my-training.yaml n_epochs=2
> ```
<!-- prettier-ignore-end -->

Each command is driven by a YAML config. The package ships a default for each
command under `src/cotorra/config/`, which you can override by passing a config
file via the appropriate CLI flag, and whose individual keys you can change on
the command line (see [Overriding config keys](#overriding-config-keys)).

## Overriding config keys

To change a few keys without writing a new config file, list them after a
command's options, as dotted paths into its config:

```sh
cotorra train -t my-training.yaml -p processed/mimic -o output \
    training_args.learning_rate=1e-4 n_epochs=2 \
    tnt_objective.mixture_components=8 '~time_based_rope' \
    'model=${model_presets.qwen_3}' model.model_args.hidden_size=256
```

The syntax borrows from
[Hydra's](https://hydra.cc/docs/advanced/override_grammar/basic/):

- `key=value` sets a key, adding it if it isn't there, e.g. to train a secondary
  head whose block is commented out. Keys aren't checked against the config, so a
  misspelled one is added quietly and does nothing. A leading `+` or `++`, as
  Hydra marks an addition, is accepted and ignored.
- `~key` deletes a key.

Overrides apply in order to the config file passed (or to the packaged default
when none is), and training saves the result with the model, as
`mdl-<run_name>-training.yaml` (`mdl-<run_name>-tuning.yaml` from
`cotorra tune`). Values are read as YAML: `1e-4` is a float, `[a, b]` a list
(lists are replaced whole), and `{weight: 2.0}` a block, merged into any block
already there.

A few things to know:

- Setting a key to `null` doesn't turn its feature off. Blocks such as
  `time_based_rope`, `balanced_toi_loss` and the `*_objective` heads switch on
  when present, even when empty: `tte_objective=` trains the TTE head with its
  defaults. Delete a block with `~` to switch it off.
- `${...}` interpolations resolve after the overrides, which is how the packaged
  configs tie keys together: `wandb.run_name` and `training_args.run_name` are
  `${run_name}`, `balanced_toi_loss.tokens_of_interest` and `score.target_tokens`
  are `${tokens_of_interest}`, and `extract.max_len` and `score.max_len` are
  `${max_seq_len}`. So `run_name=foo` names the model `mdl-foo` and the run `foo`
  for Weights & Biases and Hugging Face too, while `training_args.run_name=bar`
  renames the run for both and leaves the model's name alone. (Hugging Face
  passes that name to Weights & Biases, so `wandb.run_name` counts only when
  `training_args.run_name` is unset.) The model saved keeps the resolved values
  in its `mdl-<run_name>-training.yaml`, or `mdl-<run_name>-tuning.yaml` from
  `cotorra tune`.
- With the packaged `model_presets`, `'model=${model_presets.qwen_3}'` selects
  another preset, and a later `model.model_args` override edits that selection.
  YAML anchors, by contrast, copy as the file is read: the packaged
  `model: *llama_32` is a copy of that preset, so edit `model`, not
  `model_presets`.
- Quote anything containing `$`, which the shell would otherwise expand, and, in
  zsh, anything starting with `~`, which zsh reads as a directory name and fails
  on.
