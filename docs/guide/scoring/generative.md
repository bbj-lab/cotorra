---
description:
    Score outcomes by Monte Carlo sampling future trajectories from the model,
    for MC, SCOPE, and REACH scores, through SGLang on Linux with an NVIDIA GPU.
---

# Generative scoring

<!-- prettier-ignore-start -->
> [!EXAMPLE] `cotorra generative-score`
>
> Samples from the model `-m` for each held-out timeline in the processed data
> directory `-p`, and writes `scores-generative-<model_name>.parquet` there, or
> to `-o` if given; it needs the `gen` extra, on Linux with an NVIDIA GPU (see
> the [CLI reference](../../api/cli.md#cotorra-generative-score) for every
> option):
>
> ```sh
> cotorra generative-score -p processed/ -m output/mdl-<run_name>
> ```
<!-- prettier-ignore-end -->

**Generative scoring** (`cotorra generative-score`) Monte Carlo samples future
trajectories directly from the model. It:

1. Loads the trained model and held-out inference data.
2. Samples future trajectories for each target token.
3. Computes MC, SCOPE, and REACH scores [^1] per target token.

It samples with the [quick-sco-re](https://pypi.org/project/quick-sco-re/)
package, which comes with cotorra, through SGLang, which cotorra's `gen` extra
installs (`pip install 'cotorra[gen]>=26.11.1'`) on Linux with an NVIDIA GPU and
Python 3.11 or 3.12, or 3.13 once a Rust compiler and a few build tools are in
place; see the MIMIC-IV demo's
[generative step](../../recipes/mimic-iv-demo.md#6-predict-outcomes-generatively-linux-with-an-nvidia-gpu).

SGLang can't load a model trained with [secondary heads](../secondary-heads.md),
which cotorra saves as a `cotorra` model, so quick-sco-re refuses one. Score its
backbone instead, which has the same next-token distribution: quick-sco-re's
`export_backbone` writes it on its own, as a model trained without heads is
saved:

```sh
python -c 'from quick_sco_re import export_backbone; export_backbone("<model-home>", "<model-home>-backbone")'
cotorra generative-score -p <processed-data-home> -m <model-home>-backbone
```

## Configuration

Beyond the outcomes to score (see [Configuration](index.md#configuration)),
generative scoring reads the rest of `scoring.yaml`:

- **score**:
    - **max_len**: Maximum input length (tokens) during scoring (the bundled
      config: `${max_seq_len}`, a top-level `max_seq_len` that nothing else
      reads).
    - **n_samp**: Number of Monte Carlo samples per input per trajectory type.
    - **target_tokens**: Every matching vocabulary token becomes an outcome that
      `generative-score` samples trajectories for.
    - **end_tokens**: Tokens that naturally terminate a generated sequence (e.g.
      `EOS`).
    - **suppressed_tokens**: Tokens to suppress via logit bias during generation
      (e.g. `PAD`).
    - **batch_size**: Batch size for inference.
- **generation** _(modeled on the `pipeline_config.yaml` used by
  [quick-sco-re](https://pypi.org/project/quick-sco-re/))_:
    - **temperature**: Sampling temperature (1.0 for proper Monte Carlo
      estimation).
    - **score_inline**: If true, tracks every `score.target_tokens` outcome's
      SCOPE/REACH estimate in a single generation pass instead of a separate pass
      per outcome.
    - **methods**: Which trajectory types to run — some subset of `[M1, M2]`.
    - **end_tokens.prefixes**: Additional end-token prefixes (e.g. `DSCG`), on
      top of `score.end_tokens`.
    - **time_stopping** _(optional time-based truncation)_:
        - **enabled**: Turns on simulated-time-horizon stopping.
        - **trunc_token**: Token forced once the time horizon is exceeded.
        - **max_time_minutes**: Maximum simulated time horizon, in minutes.
        - **time_check_interval**: Tokens generated between time-horizon checks.
        - **time_token_bounds**: Map of time-bin token name to `[lo, hi]` minute
          bounds (e.g. `"TIME//1h-2h": [60, 120]`), used to estimate elapsed time
          from generated tokens.
    - **silence_restriction** _(optional; the block's presence turns it on, and
      `~generation.silence_restriction` turns it off)_: A timeline cut at a time
      ends at its last event before the cut, not at the cut, so a model
      continuing it samples as if that event had just happened, though the next
      one comes at least as long after it as the cut does. With this block, the
      first token of every trajectory is a time spacer whose bin covers that
      silence, as quick-sco-re's first-token restriction samples it, in a request
      of its own; the outcomes can't be sampled on that step, which their SCOPE
      and REACH estimates count as such. It needs a vocabulary with time spacers
      (cocoa's `insert_spacers`), whose bins it reads from `tokenizer.yaml`, and
      none of them among the outcomes. A patient silent for less than the
      shortest spacer's gap goes unrestricted. Under `time_stopping`, the first
      spacer counts towards the elapsed time, which still runs from the last
      event.
        - **duration_s** or **after_start_time_s**: The cut, in seconds after a
          timeline's first token or after its subject's `start_time`, as the
          winnowing config's `threshold` set it. `generative-score` refuses one
          that doesn't fall between a timeline's past and its future. A
          `first_occurrence` threshold cuts at an event, leaving no silence.
        - **mode**: `hard` (the default) samples the first spacer from those
          whose bin reaches the silence, in the proportions the model gives them;
          `prop` also scales down the spacer whose bin the silence falls in, by
          the share of its whole minutes that reach it.
- **engine**:
    - **mem_fraction**: Fraction of GPU memory reserved for the inference engine.
    - **patient_chunk_size**: Number of patients generated per batch.
- **prompt_overflow**: How to handle `tokens_past` longer than `score.max_len` —
  `"drop"` skips the patient, `"truncate_left"` keeps the last `max_len` tokens.
  `generative-score` refuses any other value before starting the engine.

## Outputs

- `scores-generative-<model_name>.parquet` — held-out scores, with a
  `<TOKEN>_mc_score`, `<TOKEN>_scope_score`, and `<TOKEN>_reach_score` column for
  each target token.

[^1]:
    Solo, L., McDermott, M. B. A., Parker, W. F., Ramadan, B., Burkhart, M. C., &
    Beaulieu-Jones, B. K. (2026). _Efficient generative prediction for EHR
    foundation models: The SCOPE and REACH estimators_. arXiv:2602.03730.
    <https://doi.org/10.48550/arXiv.2602.03730>
