#!/usr/bin/env python3

"""config-building helpers shared by the fixtures in conftest and by tests"""

import atexit
import copy
import functools
import importlib.resources as resources
import json
import pathlib
import shutil
import tempfile

import polars as pl
from omegaconf import OmegaConf

# On macOS the LightGBM and XGBoost wheels link `@rpath/libomp.dylib`, which
# their rpaths resolve to Homebrew's, while torch loads its own; with both
# resident, fitting a booster *segfaults the interpreter* rather than raising,
# and so does the next model torch trains, fit or no fit. `cotorra.openmp`
# explains it, and `conftest.pytest_configure` re-runs the session with torch's
# libomp alone; `conftest.boosters_usable` probes both boosters in a subprocess
# for the sessions it doesn't re-run, whose fits would otherwise take them down.
LIBOMP_HINT = (
    "torch and this boosting library resolve different libomp runtimes in this "
    "environment, which segfaults on fit; the session wasn't re-run with torch's "
    "(under a debugger or COTORRA_OPENMP_RERUN), so set DYLD_LIBRARY_PATH="
    "<venv>/lib/python3.*/site-packages/torch/lib before starting pytest"
)

# an outcome's train labels rewritten to give an estimator fewer than two
# classes to fit, as `relabel` takes them: the column set alike on every row,
# its value, and why `util.unfittable` says no estimator can be fit
ONE_CLASS_TO_FIT = {
    "always": (
        "future",
        True,
        "every train row whose past lacks it goes on to have it",
    ),
    "never": ("future", False, "no train row whose past lacks it goes on to have it"),
    "no-rows": ("past", True, "no train row's past lacks it"),
}


def relabel(home: pathlib.Path, split: str, **columns: object) -> None:
    """rewrites `split`'s inference table in `home` with `columns` replaced,
    each a polars expression or a value for every row"""
    path = home / f"{split}_for_inference.parquet"
    pl.read_parquet(path).with_columns(
        **{k: v if isinstance(v, pl.Expr) else pl.lit(v) for k, v in columns.items()}
    ).write_parquet(path)


# a bare model config naming only `model_type`: everything else is filled in
# from `LlamaConfig`'s own defaults and then overridden by `model_args` below,
# exactly as a shipped preset would be
TINY_MODEL_CONFIG = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}

TINY_MODEL_ARGS = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "max_position_embeddings": 512,
}


@functools.cache
def tiny_model_dir() -> pathlib.Path:
    """
    a throwaway directory holding just `TINY_MODEL_CONFIG` as `config.json`;
    `AutoConfig.from_pretrained` resolves a local path without consulting the
    hub, so `Trainer.model_init` builds a real `LlamaForCausalLM` (the
    architecture every shipped preset uses) with no network request and no
    access to a gated repository. Built once per session and cleaned up at
    exit, so the suite stays pure Python on disk.
    """
    home = pathlib.Path(tempfile.mkdtemp(prefix="cotorra-tiny-model-"))
    atexit.register(shutil.rmtree, home, True)
    (home / "config.json").write_text(json.dumps(TINY_MODEL_CONFIG))
    return home


def tiny_model() -> dict:
    """the `model:` block of a training config, pointing at `tiny_model_dir`"""
    return {"model_name": str(tiny_model_dir()), "model_args": dict(TINY_MODEL_ARGS)}


FAST_TRAINING_ARGS = {
    # a plain string, not a list: OmegaConf hands list-valued config entries to
    # `TrainingArguments` as `ListConfig`, which fails transformers' own
    # `isinstance(x, list)` checks; "none" is HF's own supported spelling for
    # "report to nothing" and stays a plain str through the OmegaConf merge
    "report_to": "none",
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 2,
    "save_strategy": "no",
    "eval_strategy": "no",
    "load_best_model_at_end": False,
    "logging_strategy": "no",
    "disable_tqdm": True,
    "max_steps": 4,
}


def default_cfg(package: str, name: str) -> dict:
    """a mutable copy of a shipped default config, e.g. ("cotorra", "training")"""
    return OmegaConf.to_container(
        OmegaConf.load(resources.files(f"{package}.config") / f"{name}.yaml"),
        resolve=True,
    )


def write_cfg(path: pathlib.Path, cfg: dict) -> pathlib.Path:
    """write a config mapping to `path` and return it"""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(OmegaConf.to_yaml(OmegaConf.create(cfg)))
    return path


def pad_vocabulary(path: pathlib.Path, n: int = 5_000) -> pathlib.Path:
    """
    tokenizer.yaml `path`, rewritten with `n` made-up words in its lookup and
    counts: four yaml nodes a word, so by default past the 10,000 nodes that
    omegaconf parses from 2.4 on, unless told otherwise
    """
    data = OmegaConf.to_container(OmegaConf.load(path))
    first = max(data["lookup"].values()) + 1
    for i in range(n):
        data["lookup"][f"PAD//{i}"] = first + i
        data["counts"][f"PAD//{i}"] = 1
    path.write_text(OmegaConf.to_yaml(data))
    return path


def deep_update(base: dict, overrides: dict) -> dict:
    """recursively merge `overrides` into a copy of `base`"""
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def base_training_cfg(**overrides) -> dict:
    """the shipped default training config, with a tiny model and fast training args"""
    cfg = default_cfg("cotorra", "training")
    cfg["model"] = tiny_model()
    cfg["max_seq_len"] = 16
    cfg["training_args"] = deep_update(cfg["training_args"], FAST_TRAINING_ARGS)
    cfg["wandb"] = {"project": "cotorra-tests", "run_name": "test-run"}
    cfg["run_name"] = "test-run"
    cfg["training_args"]["run_name"] = "test-run"
    cfg["tuning_args"] = {"direction": "minimize", "backend": "optuna", "n_trials": 1}
    return deep_update(cfg, overrides)


def base_extraction_cfg(**overrides) -> dict:
    """the shipped default extraction config, shrunk to the tiny model's context"""
    cfg = default_cfg("cotorra", "extraction")
    cfg["max_seq_len"] = 16
    cfg["extract"]["max_len"] = 16
    cfg["extract"]["batch_size"] = 8
    return deep_update(cfg, overrides)


def base_scoring_cfg(**overrides) -> dict:
    """the shipped default scoring config, shrunk to the tiny model's context"""
    cfg = default_cfg("cotorra", "scoring")
    cfg["max_seq_len"] = 16
    cfg["score"]["max_len"] = 16
    return deep_update(cfg, overrides)
