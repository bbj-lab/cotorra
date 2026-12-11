#!/usr/bin/env python3

"""
train a model with hyperparameter tuning
"""

import functools
import inspect
import shutil
import typing

import optuna
import torch as t
from omegaconf import OmegaConf
from transformers import TrainerCallback, TrainingArguments

from cotorra.trainer import SearchEnded, Trainer

# the search space when `tuning_args` sets no `hp_space`, as before it could
DEFAULT_HP_SPACE = {
    "learning_rate": {"type": "float", "low": 1e-4, "high": 5e-4, "log": True},
    "gradient_accumulation_steps": {"type": "int", "low": 1, "high": 3},
}

# the `tuning_args` blocks that replace optuna's default sampler and pruner: the
# module whose class each names under `type`, and the base class it must derive
# from
OPTUNA_BLOCKS = {
    "sampler": (optuna.samplers, optuna.samplers.BaseSampler),
    "pruner": (optuna.pruners, optuna.pruners.BasePruner),
}


class _PruneTrialCheckpoints(TrainerCallback):
    """deletes the search's trial checkpoints, `run-*/checkpoint-*` under
    `output_home`, as each trial ends: by then hf has loaded the trial's best,
    and the model `Tuner.train` saves is trained afresh, outside `run-*`"""

    def __init__(self, output_home):
        self.output_home = output_home

    def on_train_end(self, args, state, control, **kwargs):
        for d in self.output_home.glob("run-*/checkpoint-*"):
            shutil.rmtree(d, ignore_errors=True)


class Tuner(Trainer):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if self.cfg.get("prune_trial_checkpoints", False):
            self.trainer.add_callback(_PruneTrialCheckpoints(self.output_home))

    @staticmethod
    def optuna_hp_space(
        trial: "optuna.trial.BaseTrial", hp_space: dict | None = None
    ) -> dict[str, float | int | str | bool | None]:
        """samples each `training_args` field `hp_space` names with optuna's
        `trial.suggest_<type>`, passing it the field's other keys"""
        return {
            name: getattr(trial, f"suggest_{spec['type']}")(
                name, **{k: v for k, v in spec.items() if k != "type"}
            )
            for name, spec in (hp_space or DEFAULT_HP_SPACE).items()
        }

    @staticmethod
    def optuna_object(
        kind: typing.Literal["sampler", "pruner"],
        block: dict[str, typing.Any],
        where: str | None = None,
    ) -> optuna.samplers.BaseSampler | optuna.pruners.BasePruner:
        """builds the class of `optuna.samplers` or `optuna.pruners` (`kind`)
        that `block`'s `type` names, passing it the block's other keys, any
        holding a block with a `type` of its own (`PatientPruner`'s
        `wrapped_pruner`) built likewise first"""
        module, base = OPTUNA_BLOCKS[kind]
        where = where or f"tuning_args.{kind}"
        if not isinstance(block, dict) or "type" not in block:
            raise ValueError(
                f"{where} needs a `type`, naming a class of {module.__name__}, "
                "beside that class's arguments"
            )
        classes = {
            name: c
            for name, c in vars(module).items()
            if not name.startswith("_")
            and isinstance(c, type)
            and issubclass(c, base)
            and not inspect.isabstract(c)
        }
        if (cls := classes.get(str(block["type"]))) is None:
            raise ValueError(
                f"{where}'s type {block['type']!r} isn't one of optuna's {kind}s: "
                + ", ".join(sorted(classes))
            )
        return cls(
            **{
                k: Tuner.optuna_object(kind, v, f"{where}.{k}")
                if isinstance(v, dict) and "type" in v
                else v
                for k, v in block.items()
                if k != "type"
            }
        )

    @staticmethod
    def compute_objective(metrics: dict[str, float]) -> float:
        # hf's default sums every metric once there's more than `eval_loss`, and
        # evaluation reports each of the custom loss's terms beside it
        return metrics["eval_loss"]

    def train(self, verbose: bool = False) -> None:
        tuning_args = OmegaConf.to_container(self.cfg.tuning_args, resolve=True)
        hp_space = tuning_args.pop("hp_space", None)
        # optuna takes its sampler and pruner as objects, so a block names each;
        # one left empty, like one left out, leaves optuna's default
        for kind in OPTUNA_BLOCKS:
            if (block := tuning_args.pop(kind, None)) is not None:
                tuning_args[kind] = self.optuna_object(kind, block)
        warmup = tuning_args.pop("prune_warmup_evals", None)
        if warmup is not None:
            if "pruner" in tuning_args:
                raise ValueError(
                    "tuning_args.prune_warmup_evals sets a pruner (a `MedianPruner` "
                    "with `n_warmup_steps`), so it can't be combined with "
                    "tuning_args.pruner"
                )
            # Optuna's default pruner, but never prune before eval number `warmup`
            tuning_args["pruner"] = optuna.pruners.MedianPruner(
                n_warmup_steps=int(warmup)
            )
        if self.trainer.args.world_size > 1 and not isinstance(
            tuning_args.get("pruner"), optuna.pruners.NopPruner
        ):
            # hf stops a pruned trial in the first process alone, which goes
            # on to the next trial while the others train on, and the search
            # hangs
            self.logger.warning(
                "Trials aren't pruned across processes: hf can stop a trial in "
                "the first process alone"
            )
            tuning_args["pruner"] = optuna.pruners.NopPruner()
        # hf skips a field `TrainingArguments` lacks with a warning, so a typo would
        # run every trial alike
        if unknown := set(hp_space or {}) - set(TrainingArguments.__dataclass_fields__):
            raise ValueError(
                f"tuning_args.hp_space names {sorted(unknown)}, which aren't "
                "`TrainingArguments` fields"
            )
        ended = None
        try:
            best_trial = self.trainer.hyperparameter_search(
                hp_space=functools.partial(self.optuna_hp_space, hp_space=hp_space),
                compute_objective=self.compute_objective,
                **tuning_args,
            )
        except SearchEnded as e:  # handed to a process hf's loop still held
            ended = e
            # as hf's search, had it returned, would leave it: checkpoints taken
            # with it set skip `store_flos`, a collective the first process would
            # then wait in alone
            self.trainer.hp_search_backend = None
        if self.trainer.args.world_size > 1:
            # across processes (`torchrun`), hf runs the study in the first,
            # which alone gets the best trial back, the others None; it passes
            # the trial on, for every process to train the model with, in a
            # `SearchEnded`, which reaches any process still awaiting a trial
            # where it awaits one, should the study have ended before `n_trials`
            if ended is None:
                shared = [SearchEnded(best_trial)]
                t.distributed.broadcast_object_list(shared, src=0)
                ended = shared[0]
            best_trial = ended.best_trial
        for n, v in best_trial.hyperparameters.items():
            setattr(self.trainer.args, n, v)
        self.trainer.create_accelerator_and_postprocess()
        self.trainer.train()
        if not self.trainer.args.should_save:
            return  # as `Trainer.train` saves, from one process
        self.trainer.model.save_pretrained(self.output_home / f"mdl-{self.run_name}")

        with open(self.output_home / f"mdl-{self.run_name}-tuning.yaml", "w") as f:
            f.write(OmegaConf.to_yaml(self.cfg))

        if verbose:
            self.logger.summarize_trained_model(
                model=self.trainer.model,
                bos_token_id=self.tkzr_cfg.lookup["BOS"],
                reverse={v: k for k, v in self.tkzr_cfg.lookup.items()},
            )


if __name__ == "__main__":
    self = Tuner()
    self.train(verbose=True)
    # breakpoint()
