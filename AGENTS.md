# AGENTS.md

Guidance for coding agents (and humans) working in this repository.

## What this is

**Cotorra** (`cotorra` on PyPI) trains causal LMs on tokenized timelines
(foundation models on tokenized electronic health records), then uses them to
extract representations and score outcomes. It's a Typer CLI (`cotorra`) driven
by YAML config, downstream of [cocoa](https://github.com/bbj-lab/cocoa), which
produces its inputs. User-facing reference (data formats, every flag and config
key, model presets) lives in the user guide ([docs/guide/](docs/guide/)) and the
CLI reference ([docs/api/cli.md](docs/api/cli.md)); this file covers working on
the code.

Each stage is a `cotorra` command ([cli.py](src/cotorra/cli.py)) run by a
`Configurable` subclass, with a shipped default config in
[src/cotorra/config/](src/cotorra/config/):
[training.yaml](src/cotorra/config/training.yaml) (train, tune),
[extraction.yaml](src/cotorra/config/extraction.yaml) (extract), and
[scoring.yaml](src/cotorra/config/scoring.yaml) (the three scorers).

```
train / tune   →  extract  →  rep-based-score
               ↘  generative-score

baseline-score   (no model)
```

1. **Train / tune** ([trainer.py](src/cotorra/trainer.py),
   [tuner.py](src/cotorra/tuner.py)): `Trainer` builds the model and trains it
   through `TrainerWithCustomLoss` (an HF Trainer subclass); `Tuner` adds an
   Optuna search. → `mdl-<run_name>/` (`save_pretrained`) and
   `mdl-<run_name>-training.yaml` (`-tuning.yaml` from `tune`) under
   `--output-home`.
2. **Extract** ([extractor.py](src/cotorra/extractor.py)): hidden-state features,
   a row per row of `<split>_for_inference.parquet` in its order, led by its
   `subject_id`. `-t`/`-n`/`-d` add float32 head columns (`HEAD_COLUMNS` maps
   each head to its columns); `-l` adds `token_nll_bits`, from the LM's logits,
   so any model has it. →
   `features[-all]-<split>[-<i>-of-<n>]-<model_name>.parquet` under
   `--output-home` (default `--processed-data-home`).
3. **Score** held-out timelines:
    - `rep-based-score` ([scorer_rep_based.py](src/cotorra/scorer_rep_based.py))
      fits an `EstimatorType` on extracted features, globbed from
      `--processed-data-home` (features extracted elsewhere aren't found).
    - `generative-score`
      ([scorer_generative.py](src/cotorra/scorer_generative.py)) Monte-Carlo
      samples trajectories for MC/SCOPE/REACH scores; no `extract` needed.
    - `baseline-score` ([baselines.py](src/cotorra/baselines.py)) fits the same
      estimators with no model: `BagOfTokensScorer` (`counts`/`one-hot` bags of
      `tokens_past`), `TsfreshScorer` (`meds.parquet` up to the threshold), or
      `LightGBMEHRScorer` (the LightGBM-EHR baseline's per-code statistics of
      those rows and its 50-trial search, in `ehr_lightgbm.py`).

    `--training-home` (rep-based and baseline) fits on another directory's
    train/tuning data and scores this one's `held_out`.

| Module                                         | Class                                   | Role                                                         |
| ---------------------------------------------- | --------------------------------------- | ------------------------------------------------------------ |
| [configurable.py](src/cotorra/configurable.py) | `Configurable`                          | base: loads/merges config, holds a `Logger`                  |
| [loader.py](src/cotorra/loader.py)             | `Loader`                                | splits `tokens_times.parquet` by subject, builds HF datasets |
| [loss.py](src/cotorra/loss.py)                 | `Loss`                                  | custom losses (quantile-token, balanced-TOI) + head terms    |
| [model.py](src/cotorra/model.py)               | `CotorraForCausalLM`, `Head` subclasses | causal LM carrying any combination of secondary heads        |
| [logger.py](src/cotorra/logger.py)             | `Logger`                                | rich logging + bootstrap-CI eval summaries                   |
| [util.py](src/cotorra/util.py)                 | —                                       | batching helpers, `bootstrap_ci`                             |
| [boosters.py](src/cotorra/boosters.py)         | —                                       | the scorers' LightGBM/XGBoost defaults and early stopping    |
| [ehr_lightgbm.py](src/cotorra/ehr_lightgbm.py) | —                                       | the LightGBM-EHR baseline's features and trial search        |
| [openmp.py](src/cotorra/openmp.py)             | —                                       | on macOS, re-runs the CLI (and pytest) with torch's libomp   |

## Commands

```sh
# Dev install (Python 3.11–3.14), torch from PyTorch's CUDA 12.8 index
python -m venv .venv && . .venv/bin/activate
pip install -e '.[all]' \
    --index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://pypi.org/simple
# no NVIDIA GPU: use https://download.pytorch.org/whl/cpu as the index;
# '.[all,gen]' adds sglang for generative-score (Linux, an NVIDIA GPU, Python
# 3.11 or 3.12; 3.13 builds outlines-core: rust, gcc, g++, libssl-dev, pkg-config)

cotorra train -p <processed-data-home> -o <output-home> [--verbose]
cotorra tune -p <processed-data-home> -o <output-home>
cotorra extract -p <processed-data-home> -m <model-home> [-t -n -d -l] [--all-times]
cotorra rep-based-score -p <processed-data-home> -m <model-home> [-e <estimator>]
cotorra generative-score -p <processed-data-home> -m <model-home>  # needs [gen]
cotorra baseline-score -p <processed-data-home> -b counts|one-hot|tsfresh|lightgbm-ehr
cotorra train -t <config.yaml> ...  # replaces the default (-e extract, -s scorers)
cotorra <command> ... n_epochs=2 '~time_based_rope'  # trailing overrides
cotorra --version                   # cotorra, deps, python, cuda, gpu

ruff format . && ruff check . --fix  # before committing; CI doesn't
pytest [-m "not slow"]               # "not slow" skips the tiny training loops
pytest --cov                         # coverage as in CI (pip install pytest-cov)
zensical build [--strict]            # docs; --strict fails on a broken link or anchor
zensical serve --dev-addr 127.0.0.1:8001

# JOSS paper draft → joss-submission/paper.pdf (CI: .github/workflows/draft-pdf.yml)
(cd joss-submission && docker run --rm --volume $PWD:/data --user $(id -u):$(id -g) --env JOURNAL=joss openjournals/inara)

# Release: bump pyproject.toml `version`, commit, push a signed tag
git tag -s vYY.M.patch -m "message" && git push origin vYY.M.patch
```

## Tests and CI

- The suite ([tests/](tests/), config in [pyproject.toml](pyproject.toml),
  `pip install -e ".[test]"`) needs no network or real data:
  [tests/synth.py](tests/synth.py) writes CLIF-like raw tables that
  [tests/conftest.py](tests/conftest.py) pushes through the real cocoa pipeline,
  and the model is a tiny random `LlamaForCausalLM`. Shared config builders are
  in [tests/helpers.py](tests/helpers.py). The generative scorer's tests fake
  quick-sco-re's engine, so they run without `[gen]`. When you change behavior,
  add or update a pytest case first; run the suite locally before committing.
- `pythonpath` puts `src` ahead of site-packages so tests always exercise the
  working tree; don't drop it.
- Pass console output through `click.unstyle` before substring checks: typer
  styles help and errors when `GITHUB_ACTIONS` is set, and rich styles everything
  under `FORCE_COLOR` or `PY_COLORS`, so raw checks fail in CI.
- Known bugs not yet fixed are pinned by passing tests that assert today's
  behavior, marked `BUG (current behaviour asserted):` or `BUG:`. Grep `tests/`
  for them before reporting a bug, and flip the pinned test when you fix one.
- CI ([tests.yml](.github/workflows/tests.yml)) runs on push, PR, and weekly:
  Python 3.11–3.14, plus 3.11 with every dependency at its floor. It doesn't run
  ruff, and installs CPU torch only (no CUDA, MPS, or `[gen]`). Pushes and PRs
  touching only `joss-submission/` skip it;
  [draft-pdf.yml](.github/workflows/draft-pdf.yml) builds the paper instead.
- Keep the matrix in step with `requires-python` (which stops short of 3.15: no
  torch wheels, and the CPU index's segfaults loading a model), and raise a floor
  when code needs a newer dependency or the lowest job fails. The darwin-only
  torch 2.8 floor is for MPS; Linux's lowest job gets 2.6.
- Coverage goes to [Codecov](https://app.codecov.io/gh/bbj-lab/cotorra) by OIDC
  (no token) and is informational only: don't add a threshold or make the upload
  required, and keep `after_n_builds` in [codecov.yml](codecov.yml) equal to the
  matrix size.
- `if __name__ == "__main__":` blocks are dev scratch harnesses (hardcoded paths
  like `./processed/mimic`, a trailing `# breakpoint()`), skipped by coverage.
  Leave them.

## Architecture notes

- **The CLI is thin**: each command instantiates its stage's `Configurable` and
  calls one method. `Tuner` extends `Trainer` extends `Configurable`, so changes
  to `Trainer.__init__` or `collate_fn` affect tuning; `Loss` and `Logger` stand
  alone.
- **Config resolution** ([configurable.py](src/cotorra/configurable.py)) builds
  `self.cfg` in three layers, each overriding the last: (1) the user's config
  file, or the packaged `default_file` only when none is passed (a `DictConfig`
  is copied as is); (2) the CLI's trailing `overrides`; (3) non-`None`
  constructor kwargs. Then it resolves `${...}` interpolations in place, so a key
  naming another follows all three, and the saved `-training.yaml`, HF, and wandb
  see plain values. A passed file _replaces_ the default rather than merging, so
  a key it omits is absent (hence the backward-compatibility rule below).
- **Overrides** (`apply_overrides`, shared with cocoa): `key=value` sets or adds
  a key (so a typo adds a stray key), `~key` deletes one, a leading `+`/`++` is
  ignored. `time_based_rope`, `quantile_token_loss`, `balanced_toi_loss`, and the
  `*_objective` blocks are toggled by _presence_: `key=null` leaves one on,
  `~key` turns it off. Read optional keys with `self.cfg.get(...)` or
  `"key" in self.cfg`.
- **Hand a `Loader` (or any class built from another's config) the merged
  `self.cfg`**, never the config path, or overrides and kwargs are silently lost.
- **Packaged configs are the source of truth for defaults**, documented
  key-by-key in the user guide. `training.yaml` defines `model_presets` (YAML
  anchors) and picks one with `model:`. Tie a key to another with `${key}`
  (`extract.max_len: ${max_seq_len}`), never a YAML alias, which copies the value
  as the file is read, so an override of the anchor leaves it behind.
- **Heads** ([model.py](src/cotorra/model.py)): a model is a backbone plus any
  combination of the `Head` subclasses in `HEADS` (`tte`, `tnt`, `disposition`),
  all in one class, `CotorraForCausalLM`. A head's `name` keys its
  `<name>_objective` block, its `CotorraConfig.heads` entry, its
  `<name>_pred`/`<name>_loss` outputs, and its `HEAD_COLUMNS` entry; its `target`
  names its batch column, and its `target_weight` its per-position weights under
  `per_record`. A new head takes a `Head` subclass (implementing `scored` beside
  `loss`), its two output fields, a `HEAD_COLUMNS` entry, and an `extract` flag;
  per-record weighting adds a `target_weight`, a `per_record` option, and a
  `SCORED` entry in [loader.py](src/cotorra/loader.py). Tests hold these to
  `HEADS`. `head_options` is the one place `Trainer`, `Loader`, and `Loss` read
  head options from. With no objective, `Trainer.model_init` builds a stock HF
  model. Import `cotorra.model` before loading a saved `mdl-<run_name>/`: it
  registers `cotorra` with the HF auto classes.
- **Head internals.** Point heads (`Log1pHoursHead`: `TteHead`, `TntPointHead`)
  read a linear layer through a softplus, so they're never negative (a clamp
  would kill the gradient). With `mixture_components`, the TNT head is a
  `TntMixtureHead`, conditioned on the hidden state _and the next token's
  layer-normed embedding_ (raw embeddings sit ~50× lower), emitting a
  `ZeroInflatedLogNormalMixture` trained by NLL (`tnt_pred` empty).
  `predict_hours_to_next_token` (`extract -n`) predicts from history alone via
  `TntHead.mean_log1p_hours`, for a mixture averaged over the LM's softmax. For
  speed, `TntMixtureHead.mean_log1p_hours` splits `proj`'s first layer over
  `[h; norm(e)]` and chunks by `chunk_elements`, so a change to `proj`'s layout
  must change it too. Heads are scored unshifted over every position (whatever
  `logits_to_keep` trims), summed then normalized by the count `Head.scored`
  marks, so a batch with nothing to score still gives a gradient.
- **Inputs**, from cocoa's `pipeline`/`winnow` in `--processed-data-home`:
    - `tokens_times.parquet`: `subject_id`, `tokens`, `times`, plus
      `hours_to_end_time` for `tte_objective`. `extract` needs it too
      (`Extractor` builds a `Loader`, which asserts it exists).
    - `subject_splits.parquet`: `subject_id` → `train`/`tuning`/`held_out`.
    - `tokenizer.yaml`: a `lookup:` map including `BOS` and `EOS`. Read it with
      `load_yaml` ([configurable.py](src/cotorra/configurable.py)), never a bare
      `OmegaConf.load`, which from omegaconf 2.4 refuses any real vocabulary
      (over 10,000 nodes; each word takes four). Tests padded by `pad_vocabulary`
      hold readers to it.
    - `{train,tuning,held_out}_for_inference.parquet`: `tokens_past`, optional
      `subject_id` and `s_elapsed_past`, `<TOKEN>_past`/`<TOKEN>_future` labels.
      `Loader` keeps only the context (`subject_id`, `tokens_past` as
      `input_ids`, `s_elapsed_past` under `time_based_rope`), never anything that
      gives the outcome away, since `Extractor.extract_final` writes the batch
      back out beside the features.
    - `meds.parquet`: read only by `TsfreshScorer` and `LightGBMEHRScorer`, up to
      the last token of each row's `tokens_past` (`baselines.past_meds`).
      Baselines never read an inference table's `tokens`, which hold the future
      too, nor its `times` past that last token.
- **`Loader` caches and weights.** Per-split `{split}_tokens_times.parquet`
  caches add `s_elapsed` and `hours_to_next_token` (the TNT target, nan on a
  record's last token), regenerated when `tokens_times.parquet` is newer or a
  derived column is missing. The disposition target depends on `classes`, so it's
  labeled with `datasets.map` (uncached) before packing splits records. Under
  `per_record`, each scored token gets `mean / n` (`n` its record's scored
  tokens, `mean` their average over the split), so fragments keep their record's
  weight and weights average 1. Token-set selectors (`tokens_of_interest`,
  `target_tokens`) take fnmatch patterns (e.g. `LABEL//*`).
- **`packing`** (`Loader.get_train_data`) fills the train split's `max_seq_len`
  rows:
    - `concat` (default, `util.batched_iter`) runs shuffled, epoch-repeated
      records together, dropping the last partial row.
    - `bfd` (`util.best_fit_packed_iter`) cuts only over-long records, places
      chunks by best-fit decreasing, zero-pads rows, and adds `pad_mask` and
      `doc_pos`. Each epoch is packed apart (else a record's copies share a row
      and attend to each other); `collate_fn` masks the padding from every loss.
      `doc_masking` (`bfd` only; not yet with heads or `time_based_rope`) passes
      `doc_pos` as `position_ids`, masks each piece's first label, flattens the
      batch to one row for flash attention (refused under `nn.DataParallel`), and
      `bfd`-packs the tuning split too.
    - `pad` (`util.record_chunks_iter`) makes each chunk its own row, dropping
      one-token last chunks (no target, so nan losses). `collate_fn` right-pads
      each batch, keeping time-based RoPE's all-ones `attention_mask` (zeros
      would cost sdpa its causal fast path), and masks each row's first label (so
      HF 5.5.4's count of unmasked labels comes out right).
      `TrainerWithCustomLoss._get_dataloader` batches rows with
      `TokenBudgetBatches` (`util.token_budget_batches`): filled to
      `tokens_per_batch` padded tokens (default batch size × `max_seq_len`, per
      GPU), sorted by length over each whole pass, then shuffled with the longest
      first, and redrawn by `set_epoch`. A token budget rather than a row count
      because every step counts alike, so batches of few long rows overweight
      short records, and a record's length is its outcome (on a NICU split, the
      fitted discharge rate rose 3.4×). Under `pad`, logged terms and `eval_loss`
      are weighted by the tokens each term scores (`Loss.custom_loss`'s `counts`,
      `Head.scored`) and combined in `Loss.combine`, the one place objective
      weights are applied; other packings keep HF's row-weighted `eval_loss`.
      `Trainer.__init__` refuses `pad` with a `train_sampling_strategy` other
      than `group_by_length`, more than one process, `auto_find_batch_size`, or
      time-based RoPE under flash attention, and refuses `tokens_per_batch`
      without `pad` or below `max_seq_len`.

## Conventions

- **Style**: ruff (line length 88, double quotes, LF,
  `skip-magic-trailing-comma`, lint `E,F,I`, first-party `cocoa` and `cotorra`).
  Markdown, YAML, and JSON go through prettier (`proseWrap: always`, width 81,
  100 for YAML, 4-space tabs in Markdown; [.prettierrc.toml](.prettierrc.toml)),
  and TOML through tombi's VS Code extension (`[tool.tombi]` in
  [pyproject.toml](pyproject.toml); `tombi format`, on PyPI, does the same in the
  repo). Prettier would merge a callout's `> [!TYPE] title` line into the text
  below, so wrap callouts in `<!-- prettier-ignore-start -->` and
  `<!-- prettier-ignore-end -->`.
- **`import torch as t`**, never `import torch`.
- Files open with `#!/usr/bin/env python3` and a short lowercase module
  docstring; method docstrings are terse and lowercase.
- **Type hints**: hint a new function's parameters and return (`-> None`
  included) where the hints come out short and accurate; if a precise one would
  sprawl or need a `cast`, a `# type: ignore`, or reshaped code (no type checker
  runs), use a simpler one (`dict[str, Any]`) or none. Write `X | None` when the
  default is `None`; hint lists read from config `collections.abc.Sequence`
  (they're `ListConfig`s). Annotations run at import on 3.11: quote forward
  references, skip 3.12+ names like `typing.override`. Typer reads `cli.py`'s
  annotations, so changing one changes the CLI.
- **Logging** goes through `self.logger`, not `print`. The CLI uses
  `rich.print`/`Console` for spinners and `✓ …completed` summaries, as a new
  command should.
- **Configs stay backward compatible with what's on PyPI**: an old config missing
  a newer key must run exactly as before. This covers released code only;
  unreleased behavior can change freely. `pip index versions cotorra` lists the
  releases, `git grep <key> v<version> -- src/` shows whether one had a key, and
  `git merge-base --is-ancestor <commit> v<version>` whether it had a commit.
  Since nothing fills in a missing key, the code's fallback decides:
    - a new feature stays off when its block is absent;
    - a new key in an existing block falls back to the old behavior:
      `(self.cfg.block or {}).get("key", <old value>)` (an empty block parses to
      `None`);
    - existing keys keep their name, meaning, and default (a key that has to
      change keeps accepting its old spelling); optional keys stay optional;
    - a new block in a packaged YAML ships commented out;
    - new fields in saved model configs (`CotorraConfig`, head options) default
      to the old behavior, so older checkpoints load and behave as before;
    - add a pytest case showing a config without the new key gives the old
      output.

    Fixing a key to do what it documents isn't a break: `custom_loss: true` with
    `gradient_accumulation_steps` now averages micro-batches' gradients rather
    than summing them, and on `custom_loss: false`, `CotorraForCausalLM.forward`
    weights each head's term by its micro-batch's share of `num_items_in_batch`,
    so it scales as HF scales the LM term. A deprecated key stays honored with a
    `FutureWarning` (Python hides `DeprecationWarning`), as `label_weighted_loss`
    is. The one deliberate exception: the packaged `training.yaml` swapped its
    `label_weighted_loss` block for `balanced_toi_loss`.

- **Versioning is CalVer** `YY.M.patch`; `__version__` comes from package
  metadata. 26.6.0 was the first PyPI release (`v26.4.0` never shipped). Pushing
  a `v*` tag runs [publish.yml](.github/workflows/publish.yml), which publishes
  to PyPI and TestPyPI in parallel by trusted publishing (OIDC), with Sigstore
  attestations. It fails unless the tag is `v` + `version`, points at the built
  commit, and is signed (`git tag -s`) with the release key pinned in
  `RELEASE_KEY`. Never build and upload by hand. PyPI refuses direct URL
  requirements (`name @ git+…`), even in extras, so keep every requirement to a
  package on PyPI.
- **Keep docs in sync when behavior changes**: the user guide
  ([docs/guide/](docs/guide/), which documents every config key, with scoring its
  own section, [docs/guide/scoring/](docs/guide/scoring/)), the recipes
  ([docs/recipes/](docs/recipes/)), the CLI reference
  ([docs/api/cli.md](docs/api/cli.md); repaste its
  `COLUMNS=75 cotorra <command> --help` blocks when a flag changes),
  [README.md](README.md), and the shipped configs.
    - [docs/index.md](docs/index.md) includes the README's `intro`, `install`,
      and `references` sections (between `<!-- --8<-- [start:<name>] -->` and
      `[end:<name>]` markers; a missing marker fails the build). The README is
      the PyPI description, so the rest of it links into the docs absolutely
      (`https://cotorra.readthedocs.io/latest/…`).
    - Recipes each have a `nav` entry and link the guide relatively
      (`../guide/<page>.md`). The end-to-end dev workflow is in
      [development-workflow.md](docs/recipes/development-workflow.md).
    - Rerun [mimic-iv-demo.md](docs/recipes/mimic-iv-demo.md), which quotes its
      outputs (parameter count, losses, AUCs, timings, warnings), after changing
      a shipped config, a loss, the scorers or baselines, or cocoa's demo, and
      without a Hugging Face token, as the public would.
    - [docs/img/scoring-approaches.svg](docs/img/scoring-approaches.svg) is the
      JOSS paper's Figure 1, converted with `pdftocairo -svg` (which outlines its
      fonts); convert a revision the same way.

## Gotchas

- Never commit `data-raw/`, `processed/`, `output/`, or `wandb/` (real patient
  data and models trained on it). Nor put any of it in an issue, a pull request,
  or a screenshot. `processed` is a symlink to `../cocoa/processed`; `.venv/`,
  `dist/`, `build/`, and `site/` are generated.
- Editing a shipped `src/cotorra/config/*.yaml` changes every user's defaults;
  usually pass a separate config with `-t`, `-e`, or `-s` instead.
- **Install with pip, from the PyTorch index** (the two-index `pip install`
  above); a plain `pip install cotorra` resolves torch wrongly. The repo keeps no
  `uv.lock`, so don't run `uv lock`, `uv sync`, `uv run`, or `uv add`, which make
  one; `uv sync` also strips `.venv` of packages the lock lacks.
- **`generative-score` needs `[gen]`**, which holds just sglang. quick-sco-re, a
  base dependency, imports sglang only in `create_engine`, and
  `test_neither_the_cli_nor_the_scorer_imports_sglang` keeps cotorra from
  importing it at load (else a base install runs no command). `create_engine`
  refuses a model with heads; `quick_sco_re.export_backbone` writes its stock
  backbone. sglang has wheels only for Linux (glibc ≥ 2.34) on Python 3.11–3.13;
  elsewhere pip quietly resolves `cotorra[gen]` to 26.11.0, so keep the docs'
  `>=26.11.1` floor.
- **Time-based RoPE must match** between training and extraction, with the same
  `sec_per_pos_id`, which isn't saved with the model (it's in
  `mdl-<run_name>-training.yaml`, or `-tuning.yaml` from `tune`).
  `generative-score` can't honor it: SGLang gets only `tokens_past` and assigns
  sequential positions.
- **`extract`'s head flags read the saved model**, not the config: `-t`/`-n`/`-d`
  need a checkpoint whose `config.heads` has the head (`_check_heads` refuses
  others, though only after loading the model and `Loader`). `*_objective` blocks
  in the extraction config don't enable them; they only make the `Loader` load
  training targets (a `tte_objective` then fails without `hours_to_end_time`).
- **`remove_unused_columns: false`** in `training_args` is required, or HF drops
  `s_elapsed` (time-based RoPE) and `bfd`'s `pad_mask` and `doc_pos`.
- **Position ids that don't step by 1 read as packed sequences.** With no
  `attention_mask` and no KV cache, transformers' `create_causal_mask` starts a
  new sequence at each such jump and masks attention across it. `doc_masking`
  relies on this (`model_init` disables the cache under it). Time-based RoPE's
  ids jump at every gap, so both collators pass an all-ones `attention_mask` to
  prevent it. Flash attention drops that mask and splits one-row batches anyway,
  so time-based RoPE with flash attention needs batches of more than one row
  (hence the `pad` refusal; avoid `per_device_train_batch_size: 1`). HF sets
  `training_args.use_cache` on the model it builds in `__init__`, not the one
  `model_init` rebuilds in `train()`.
- **`label_smoothing_factor` only smooths HF's own loss**: it does nothing on
  `custom_loss: true` (`Trainer.__init__` warns), and with heads on
  `custom_loss: false`, HF would drop the head terms and smooth unshifted labels
  (`Trainer.__init__` refuses).
- **A -100 label isn't a target**: cross-entropy skips it, but a term indexing a
  per-token table (`label_to_cat`, `balanced_toi_flag`) must clamp and mask it,
  or it wraps to the end of the vocabulary.
- **tsfresh spawns workers** (`n_jobs`, half the CPUs) that re-import the calling
  script where Python spawns (macOS; Linux from 3.14), so scripts need a
  `__main__` guard; tests pass `n_jobs=0`. It's imported lazily in
  `baselines.tsfresh_features` (a slow import).
- **On macOS, `cotorra` and pytest re-exec themselves.** LightGBM's and XGBoost's
  wheels load Homebrew's libomp while torch loads its own, and two OpenMP
  runtimes in one process segfault, whichever is used first. So
  [openmp.py](src/cotorra/openmp.py) re-execs with torch's `lib` first on
  `DYLD_LIBRARY_PATH`: `cotorra.openmp:main` is the console script (`cli.main`
  stays for `python -m`), and `tests/conftest.py`'s `pytest_configure` re-runs
  pytest after stopping capture. Neither re-runs under `COTORRA_OPENMP_RERUN`
  (set by the re-run, against loops), a debugger, or Jupyter, where
  `conftest.boosters_usable` skips booster fits. Keep `openmp.py` to the standard
  library. CI never runs macOS; only `test_openmp.py`'s fakes cover it.
- **`--resume-from-checkpoint` is safe to pass unconditionally**: with no
  checkpoint, training starts from scratch.
- **Across processes (`torchrun`)**, `Trainer.__init__` builds the `Loader` and
  its datasets in `TrainingArguments.main_process_first`, the `Loader` writes its
  split caches whole (`sink_whole`), and only `args.should_save` saves.
  `Tuner.train` broadcasts the best trial, which hf returns only to the first
  process, in a `SearchEnded`: should the first's study end before `n_trials` (a
  `GridSampler`'s grid tried, a `timeout`), it reaches the others still in hf's
  loop over `n_trials`, where `TrainerWithCustomLoss.train` raises it to let them
  out. It also turns pruning off, since hf prunes in the first process alone and
  the others hang. On macOS, `torchrun`'s processes each train alone on MPS; for
  a real gloo process group, pass `training_args.use_cpu=true`, with
  `--master_addr 127.0.0.1 --master_port <port>` and `GLOO_SOCKET_IFNAME=lo0`.
- **Docs** build with [Zensical](https://zensical.org) from
  [zensical.toml](zensical.toml) (tombi, 4-space indents; tombi sorts keys only
  where a schema asks, and `[tool.tombi.schema]` turns schemas off, so keep a
  table's keys alphabetical by hand). [extra.css](docs/stylesheets/extra.css)
  paints the `modern` theme in UChicago colors and hides every page's table of
  contents; cocoa's docs share the stylesheet, overrides, social card layout, and
  theme settings, so change both sites together. [docs/index.md](docs/index.md)
  wraps the README's `intro` in a `.hero` block whose title, badge paragraph, and
  tagline blockquote the stylesheet centers, so keep that order. Zensical
  silently skips plugins it lacks (`git-revision-date-localized` until 0.1.3, the
  docs extra's floor), and its `.cache/` misses dependency upgrades: run
  `zensical build --clean` after one.
- **`llmstxt`** (in [zensical.toml](zensical.toml)) writes `llms.txt`,
  `llms-full.txt`, and the markdown that each page's copy button copies, only for
  the pages its `sections` name. So a new page goes there too, where it sits in
  `nav`: each section's closing glob adds a page left out, but at the section's
  end. The sections keep the nav's order, not alphabetical. Read the Docs builds
  with `--strict`, so a broken link or anchor, or a section entry for a page that
  doesn't exist, fails it, a pull request's preview included.
- **Link previews** (Slack and the like) show each page's social card, which the
  `social` plugin draws from [layouts/cotorra.yml](layouts/cotorra.yml) in
  Montserrat, fetched from Google Fonts on a cold cache. The card's `og:image`
  and `og:url`, like each page's canonical link, hang off `site_url`, which needs
  a version's path (the bare domain 404s), so
  [.readthedocs.yaml](.readthedocs.yaml) writes in `READTHEDOCS_CANONICAL_URL`
  before building. A layout must end in `.yml`; a missing one only warns. Card
  text wraps only at spaces and cuts off a word too wide for it, so look at
  `site/assets/images/social/` after adding a long nav title. The favicon is a
  PNG because Slack's image proxy refuses SVGs. Slack appears to show a card in
  full only given a `twitter:card` written with `name=`, not the `property=` the
  plugin writes, so [overrides/main.html](overrides/main.html) adds one; without
  it Slack shows a square crop of the card. Each page's front-matter
  `description:` (a sentence of at most 160 characters, without `: `, as YAML
  reads that as a key) is its search snippet and preview text, so give a new page
  one; the home page takes `site_description`.
