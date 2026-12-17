<!-- --8<-- [start:intro] -->

<p align="center">
<img src="https://raw.githubusercontent.com/bbj-lab/cotorra/main/img/cotorra.png" alt="friendly parrot" width="400" class="off-glb" />
</p>

# Cotorra: a configurable trainer

[![PyPI Version](https://img.shields.io/pypi/v/cotorra)](https://pypi.org/project/cotorra/)
[![DOI](https://raw.githubusercontent.com/bbj-lab/cotorra/main/img/1193885071.svg)](https://doi.org/10.5281/zenodo.20414127)
[![SWH](https://archive.softwareheritage.org/badge/origin/https://github.com/bbj-lab/cotorra/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/bbj-lab/cotorra)
[![tests](https://github.com/bbj-lab/cotorra/actions/workflows/tests.yml/badge.svg)](https://github.com/bbj-lab/cotorra/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/bbj-lab/cotorra/graph/badge.svg?token=93WBN0HCUV)](https://codecov.io/gh/bbj-lab/cotorra)

> 🦜 the wild parakeet of Chicago's south side

## About

This repo provides a configurable trainer for generative event models on
tokenized timelines. It also supports three types of downstream inference on
held-out data: (i) representation-based, (ii) generative, and (iii) inference via
supervised training heads. _Cotorra_ is a Spanish term for a small-to-medium
sized parrot, particularly the Monk parakeet. Monk parakeets were introduced to
the south side of Chicago, where they have flourished. [^1] The library benefits
from previous experience training foundation models on tokenized electronic
health records. [^2] [^3] [^4] [^5] [^6]

<!-- --8<-- [end:intro] -->

<!-- --8<-- [start:install] -->

## Installation

Install the latest release from PyPI:

```sh
pip install "cotorra" \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple
```

This installs the `cotorra` command. To see it run end to end on public data,
follow the
[MIMIC-IV demo](https://cotorra.readthedocs.io/latest/recipes/mimic-iv-demo/).

`cotorra generative-score` also needs SGLang, which the `gen` extra installs
(`pip install "cotorra[gen]>=26.11.1"`) on Linux with an NVIDIA GPU and Python
3.11 or 3.12, or 3.13 once a Rust compiler and a few build tools are in place;
see the MIMIC-IV demo's
[generative step](https://cotorra.readthedocs.io/latest/recipes/mimic-iv-demo/#6-predict-outcomes-generatively-linux-with-an-nvidia-gpu).

<!-- --8<-- [end:install] -->

## Usage

Each stage of the pipeline is a `cotorra` command, driven by a YAML config:

```
train / tune  →  extract  →  rep-based-score
               ↘  generative-score

baseline-score (transformer-free)
```

The [documentation](https://cotorra.readthedocs.io/latest/) covers:

- [Inputs](https://cotorra.readthedocs.io/latest/guide/inputs/): the tokenized
  timelines and tables the commands read, as
  [cocoa](https://pypi.org/project/cocoa-tokenizer/) writes them.
- [`cotorra train` / `cotorra tune`](https://cotorra.readthedocs.io/latest/guide/training/):
  fits a model. How records are
  [packed into rows](https://cotorra.readthedocs.io/latest/guide/packing/) and
  the
  [secondary heads](https://cotorra.readthedocs.io/latest/guide/secondary-heads/),
  if any, trained alongside next-token prediction are customizable.
- [`cotorra extract`](https://cotorra.readthedocs.io/latest/guide/extraction/):
  extracts hidden-state representations and head predictions from a trained
  model.
- [`cotorra rep-based-score` / `cotorra generative-score`](https://cotorra.readthedocs.io/latest/guide/scoring/):
  scores outcomes on held-out data, from an estimator fit on extracted features
  or from sampled trajectories. A
  [supervised head](https://cotorra.readthedocs.io/latest/guide/scoring/supervised-training-heads/)
  can score them too, and
  [`cotorra baseline-score`](https://cotorra.readthedocs.io/latest/guide/scoring/baselines/)
  scores them with baselines that need no model, for comparison.
- [Configuration](https://cotorra.readthedocs.io/latest/guide/configuration/):
  the YAML config each command reads, and how to change its keys on the command
  line.
- The [CLI reference](https://cotorra.readthedocs.io/latest/api/cli/), with every
  command's options, and the
  [recipes](https://cotorra.readthedocs.io/latest/recipes/), worked examples from
  a run on public data to transfer learning.

## Contributing

Bug reports, fixes, recipes, and new features are all welcome. The
[contributing guide](https://github.com/bbj-lab/cotorra/blob/main/CONTRIBUTING.md)
explains how to report an issue, set up a development install, and open a pull
request.

<!-- --8<-- [start:references] -->

[^1]:
    Gersony, L. (2022, January 23). The quiet victory of Chicago’s Monk
    parakeets. _The Chicago Maroon_.
    <https://chicagomaroon.com/28830/grey-city/quiet-protest-chicagos-monk-parakeets/>

[^2]:
    Burkhart, M. C., Ramadan, B., Liao, Z., Chhikara, K., Rojas, J. C., Parker,
    W. F., & Beaulieu-Jones, B. K. (2025). _Foundation models for electronic
    health records: Representation dynamics and transferability_.
    arXiv:2504.10422. <https://doi.org/10.48550/arXiv.2504.10422>

[^3]:
    Burkhart, M. C., Ramadan, B., Solo, L., Parker, W. F., & Beaulieu-Jones, B.
    K. (2026). Quantifying surprise in clinical care: Detecting highly
    informative events in electronic health records with foundation models. _Pac.
    Symp. Biocomput._, _31_, 173–188.
    <https://doi.org/10.1142/9789819824755_0013>

[^4]:
    Solo, L., McDermott, M. B. A., Parker, W. F., Ramadan, B., Burkhart, M. C., &
    Beaulieu-Jones, B. K. (2027). Efficient generative prediction for EHR
    foundation models: The SCOPE and REACH estimators. _Int. Conf. Learn.
    Represent. (ICLR)_
    <https://openreview.net/forum?id=I375E7ynDc&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3DICLR.cc%2F2027%2FConference%2FAuthors%23your-submissions)>

[^5]:
    Lee, I., Solo, L., Burkhart, M. C., Ramadan, B., Parker, W. F., &
    Beaulieu-Jones, B. K. (2026). Representation before training: A fixed-budget
    benchmark for generative medical event models. _Mach. Learn. Health (ML4H)_
    <https://doi.org/10.48550/arXiv.2604.16775>

[^6]:
    Burkhart, M. C., Solo, L., Lee, I., Charles, S., Liao, Z., Chhikara, K.,
    Therese, D., Liao, W.-T., Gao, C. A., Parker, W. F., & Beaulieu-Jones, B. K.
    (2026). _Federated generative event models for tokenized electronic health
    records_. arXiv:2608.02939. <https://doi.org/10.48550/arXiv.2608.02939>

<!-- --8<-- [end:references] -->

<!--

Run in tmux:
```
tmux new -s co || tmux a -t co
```

Format:
```sh
ruff format .
ruff check . --fix
```

Send to bbj-lab1:
```
rsync -avht \
 --delete \
 --exclude "processed" \
 --exclude "data-raw" \
 --exclude "output" \
 --exclude "wandb" \
 --exclude ".venv" \
 --exclude ".idea" \
 ~/Documents/chicago/cotorra \
 bbj-lab1:~
```

```
for d in data-raw processed; do ln -s /mnt/bbj-lab/users/burkh4rt/$d $d; done
ds='mimic-icu'
cotorra train \
		--training-config src/cotorra/config/training.yaml \
		--processed-data-home processed/mimic-icu \
		--output-home output/test \
    --resume-from-checkpoint \
    --verbose
```

Send to randi:
```
for d in data-raw processed; do ln -s /gpfs/data/bbj-lab/users/burkh4rt/$d $d done
```
```
rsync -avh \
 --exclude "output" \
 --exclude "processed" \
 --exclude "data-raw" \
 --exclude "logs" \
 --exclude "wandb" \
 --exclude ".venv/" \
 --exclude ".idea/" \
 ~/Documents/chicago/cotorra \
 randi:/gpfs/data/bbj-lab/users/burkh4rt
```

```
srun -p gpuq \
 --gres=gpu:1 \
 --time=8:00:00 \
 --job-name=adhoc \
 --pty bash -i
. .venv/bin/activate
```

Make docs:
```
zensical build
zensical serve --dev-addr 127.0.0.1:8002
```

Make tag and send to pypi and testpypi (pushing a `v*` tag runs
`.github/workflows/publish.yml`, which builds and uploads to both):
```
git tag -s v26.11.1 -m "baselines and quick-sco-re"
git push origin v26.11.1
git push upstream v26.11.1
```

-->
