#!/usr/bin/env python3

"""tests for cotorra.tuner.Tuner"""

import re

import optuna
import pytest
import torch as t
import transformers
from helpers import base_training_cfg, default_cfg, write_cfg
from omegaconf import OmegaConf
from transformers import TrainingArguments
from transformers.trainer_utils import BestRun
from transformers.training_args import ParallelMode

from cotorra.trainer import SearchEnded
from cotorra.tuner import DEFAULT_HP_SPACE, Tuner, _PruneTrialCheckpoints


def test_optuna_hp_space_suggests_expected_ranges():
    study = optuna.create_study(direction="minimize")
    trial = study.ask()
    space = Tuner.optuna_hp_space(trial)
    assert set(space.keys()) == {"learning_rate", "gradient_accumulation_steps"}
    assert 1e-4 <= space["learning_rate"] <= 5e-4
    assert 1 <= space["gradient_accumulation_steps"] <= 3


def test_optuna_hp_space_only_suggests_keys_training_arguments_accepts():
    from transformers import TrainingArguments

    study = optuna.create_study(direction="minimize")
    space = Tuner.optuna_hp_space(study.ask())
    for key in space:
        assert (
            hasattr(TrainingArguments, key)
            or key in TrainingArguments.__dataclass_fields__
        )


def test_the_packaged_config_searches_the_default_space():
    """so a run without a config file searches what a config without
    `hp_space` does"""
    assert default_cfg("cotorra", "training")["tuning_args"]["hp_space"] == (
        DEFAULT_HP_SPACE
    )


def test_optuna_hp_space_samples_a_configured_space():
    hp_space = {
        "weight_decay": {"type": "float", "low": 0.0, "high": 0.1, "step": 0.05},
        "warmup_steps": {"type": "int", "low": 2, "high": 8, "log": True},
        "lr_scheduler_type": {"type": "categorical", "choices": ["linear", "cosine"]},
    }
    study = optuna.create_study(direction="minimize")
    for _ in range(5):
        space = Tuner.optuna_hp_space(study.ask(), hp_space)
        assert set(space.keys()) == set(hp_space)
        assert space["weight_decay"] in (0.0, 0.05, 0.1)
        assert isinstance(space["warmup_steps"], int)
        assert 2 <= space["warmup_steps"] <= 8
        assert space["lr_scheduler_type"] in ("linear", "cosine")


def _tuner(processed, tmp_path_factory, hp_space) -> Tuner:
    cfg = base_training_cfg()
    cfg["tuning_args"]["hp_space"] = hp_space
    return Tuner(
        training_cfg=write_cfg(
            tmp_path_factory.mktemp("tuner-hp-space-cfg") / "training.yaml", cfg
        ),
        processed_data_home=processed,
        output_home=tmp_path_factory.mktemp("tuner-hp-space-output"),
    )


def test_train_searches_the_configured_space(processed, tmp_path_factory, monkeypatch):
    """`hp_space` reaches the search as its sampler, not as an optuna kwarg"""
    hp_space = {"weight_decay": {"type": "float", "low": 0.0, "high": 0.1}}
    tuner = _tuner(processed, tmp_path_factory, hp_space)
    searched = {}

    def search(**kwargs):
        searched.update(kwargs)
        raise InterruptedError

    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", search)
    with pytest.raises(InterruptedError):
        tuner.train()
    # still in the config, which the tuning yaml saved beside the model records
    assert "hp_space" in tuner.cfg.tuning_args
    assert searched["n_trials"] == 1
    trial = optuna.create_study(direction="minimize").ask()
    assert set(searched["hp_space"](trial)) == {"weight_decay"}


def test_train_rejects_a_field_training_arguments_lacks(
    processed, tmp_path_factory, monkeypatch
):
    hp_space = {"learning_rte": {"type": "float", "low": 1e-4, "high": 5e-4}}
    tuner = _tuner(processed, tmp_path_factory, hp_space)
    # it fails before searching, rather than once the trials have all run
    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", pytest.fail)
    with pytest.raises(ValueError, match="learning_rte"):
        tuner.train()


def test_the_search_minimizes_the_eval_loss_alone():
    """not hf's default objective, which sums every metric evaluation reports
    once there's more than `eval_loss`, as there is with the custom loss's terms"""
    metrics = {
        "eval_loss": 3.0,
        "eval_x_ent_loss": 2.0,
        "eval_quantile_token_loss": 0.02,
        "epoch": 1.0,
    }
    assert Tuner.compute_objective(metrics) == 3.0


def test_tuner_inherits_the_trainer_wiring(processed, tmp_path_factory):
    """`Tuner` only adds the search; model/loss/collator must be the same"""
    cfg_path = write_cfg(
        tmp_path_factory.mktemp("tuner-wiring-cfg") / "training.yaml",
        base_training_cfg(),
    )
    tuner = Tuner(
        training_cfg=cfg_path,
        processed_data_home=processed,
        output_home=tmp_path_factory.mktemp("tuner-wiring-output"),
    )
    assert tuner.trainer.compute_loss_func is tuner.loss
    assert tuner.trainer.data_collator == tuner.collate_fn
    assert tuner.cfg.tuning_args.n_trials == 1


@pytest.mark.slow
def test_train_runs_one_trial_and_saves_model_and_tuning_config(
    processed, tmp_path_factory
):
    cfg_path = write_cfg(
        tmp_path_factory.mktemp("tuner-cfg") / "training.yaml", base_training_cfg()
    )
    out = tmp_path_factory.mktemp("tuner-output")
    tuner = Tuner(training_cfg=cfg_path, processed_data_home=processed, output_home=out)

    tuner.train()

    model_dir = out / f"mdl-{tuner.run_name}"
    assert model_dir.is_dir()
    assert (model_dir / "config.json").is_file()
    assert (out / f"mdl-{tuner.run_name}-tuning.yaml").is_file()


def tuner_with(processed, tmp_path, tuning_args: dict, **kwargs) -> Tuner:
    """a `Tuner` whose config's `tuning_args` are `tuning_args`, writing under
    `tmp_path / "out"`"""
    cfg = base_training_cfg()
    cfg["tuning_args"] = tuning_args
    return Tuner(
        training_cfg=write_cfg(tmp_path / "training.yaml", cfg),
        processed_data_home=processed,
        output_home=tmp_path / "out",
        **kwargs,
    )


def recorded_studies(monkeypatch) -> list[optuna.Study]:
    """the studies hf's search creates from here on, as it creates them"""
    studies = []
    create_study = optuna.create_study

    def recorded(**kwargs):
        studies.append(create_study(**kwargs))
        return studies[-1]

    monkeypatch.setattr(optuna, "create_study", recorded)
    return studies


def searched_with(tuner, monkeypatch) -> dict:
    """the keywords `Tuner.train` hands hf's search, which stops there"""
    searched = {}

    def search(**kwargs):
        searched.update(kwargs)
        raise InterruptedError

    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", search)
    with pytest.raises(InterruptedError):
        tuner.train()
    return searched


def test_every_tuning_arg_but_the_space_reaches_the_search_as_it_is(
    processed, tmp_path, monkeypatch
):
    """`direction`, `backend` and `n_trials`, and any other key -- an optuna
    `timeout`, say -- as the keywords of hf's `hyperparameter_search`, beside
    the sampler built from `hp_space` and the objective"""
    tuning_args = {
        "direction": "maximize",
        "backend": "optuna",
        "n_trials": 3,
        "timeout": 600,
        "study_name": "a-study",
    }
    hp_space = {"weight_decay": {"type": "float", "low": 0.0, "high": 0.1}}
    tuner = tuner_with(processed, tmp_path, tuning_args | {"hp_space": hp_space})
    searched = searched_with(tuner, monkeypatch)
    assert set(searched) == set(tuning_args) | {"hp_space", "compute_objective"}
    assert {k: searched[k] for k in tuning_args} == tuning_args
    assert searched["compute_objective"] is Tuner.compute_objective


def test_prune_warmup_evals_hands_the_search_a_median_pruner_that_waits(
    processed, tmp_path, monkeypatch
):
    """optuna's default pruner, but never before evaluation `prune_warmup_evals`
    of a trial, its steps being evaluations (`_report_to_hp_search`); the key
    itself goes no further, as no keyword of hf's search"""
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 2}
    tuner = tuner_with(processed, tmp_path, tuning_args | {"prune_warmup_evals": 3})
    searched = searched_with(tuner, monkeypatch)
    assert "prune_warmup_evals" not in searched
    assert isinstance(searched["pruner"], optuna.pruners.MedianPruner)
    assert searched["pruner"]._n_warmup_steps == 3
    # without the key, optuna's own default
    tuner = tuner_with(processed, tmp_path / "default", tuning_args)
    assert "pruner" not in searched_with(tuner, monkeypatch)


@pytest.mark.parametrize(
    "pruning",
    [{}, {"prune_warmup_evals": 3}, {"pruner": {"type": "HyperbandPruner"}}],
    ids=["default", "prune_warmup_evals", "pruner"],
)
def test_trials_are_not_pruned_across_processes(
    pruning, processed, tmp_path, monkeypatch, logged_warnings
):
    """
    under `torchrun`, hf stops a pruned trial in the first process alone, which
    goes on to the next trial while the others train on, and the search hung
    at its first pruned trial (the shipped 10 trials can prune from the 6th),
    whichever pruner the config asks for
    """
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 2}
    tuner = tuner_with(processed, tmp_path, tuning_args | pruning)
    monkeypatch.setattr(TrainingArguments, "world_size", property(lambda _: 2))
    searched = searched_with(tuner, monkeypatch)
    assert isinstance(searched["pruner"], optuna.pruners.NopPruner)
    assert logged_warnings == [
        "Trials aren't pruned across processes: hf can stop a trial in the first "
        "process alone"
    ]


def test_a_config_asking_for_no_pruning_goes_unwarned_across_processes(
    processed, tmp_path, monkeypatch, logged_warnings
):
    tuning_args = {
        "direction": "minimize",
        "backend": "optuna",
        "n_trials": 2,
        "pruner": {"type": "NopPruner"},
    }
    tuner = tuner_with(processed, tmp_path, tuning_args)
    monkeypatch.setattr(TrainingArguments, "world_size", property(lambda _: 2))
    searched = searched_with(tuner, monkeypatch)
    assert isinstance(searched["pruner"], optuna.pruners.NopPruner)
    assert logged_warnings == []


# ------------------------------------------------- the sampler and the pruner


def test_sampler_and_pruner_blocks_hand_the_search_the_optuna_objects_they_name(
    processed, tmp_path, monkeypatch
):
    """
    each `type` a class of `optuna.samplers` or `optuna.pruners`, built with
    the block's other keys, which hf hands to `optuna.create_study`; the config,
    which the tuning yaml saves beside the model, keeps the blocks as written
    """
    blocks = {
        "sampler": {"type": "TPESampler", "n_startup_trials": 3, "seed": 7},
        "pruner": {"type": "HyperbandPruner", "min_resource": 2, "reduction_factor": 2},
    }
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 2}
    tuner = tuner_with(processed, tmp_path, tuning_args | blocks)
    searched = searched_with(tuner, monkeypatch)
    sampler, pruner = searched["sampler"], searched["pruner"]
    assert type(sampler) is optuna.samplers.TPESampler
    assert sampler._n_startup_trials == 3
    # seeded, it draws what another sampler given that seed does
    twin = optuna.samplers.TPESampler(n_startup_trials=3, seed=7)
    drawn = [
        optuna.create_study(sampler=s).ask().suggest_float("x", 0.0, 1.0)
        for s in (sampler, twin)
    ]
    assert drawn[0] == drawn[1]
    assert type(pruner) is optuna.pruners.HyperbandPruner
    assert (pruner._min_resource, pruner._reduction_factor) == (2, 2)
    assert OmegaConf.to_container(tuner.cfg.tuning_args) == tuning_args | blocks


def test_command_line_overrides_set_the_sampler_and_pruner(
    processed, tmp_path, monkeypatch
):
    """as `cotorra tune ... tuning_args.sampler.type=RandomSampler` does, a key
    at a time or a block at once"""
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 2}
    overrides = [
        "tuning_args.sampler.type=RandomSampler",
        "tuning_args.sampler.seed=3",
        "tuning_args.pruner={type: PatientPruner, patience: 2, "
        "wrapped_pruner: {type: MedianPruner}}",
    ]
    tuner = tuner_with(processed, tmp_path, tuning_args, overrides=overrides)
    searched = searched_with(tuner, monkeypatch)
    assert type(searched["sampler"]) is optuna.samplers.RandomSampler
    assert type(searched["pruner"]) is optuna.pruners.PatientPruner
    assert type(searched["pruner"]._wrapped_pruner) is optuna.pruners.MedianPruner


@pytest.mark.parametrize("how", ["absent", "empty"])
def test_without_sampler_or_pruner_blocks_optuna_builds_its_own(
    how, processed, tmp_path, monkeypatch
):
    """the search is handed neither, as before the blocks could be set, so
    `optuna.create_study` builds its default sampler and pruner -- whether the
    keys are left out or left empty"""
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 1}
    if how == "empty":
        tuning_args |= {"sampler": None, "pruner": None}
    searched = searched_with(tuner_with(processed, tmp_path, tuning_args), monkeypatch)
    assert "sampler" not in searched and "pruner" not in searched


def test_a_block_holding_a_block_with_a_type_builds_that_one_first():
    """as `PatientPruner` wraps another pruner; a block with no `type`, as
    `GridSampler`'s `search_space`, goes to the class as it is"""
    pruner = Tuner.optuna_object(
        "pruner",
        {
            "type": "PatientPruner",
            "patience": 2,
            "wrapped_pruner": {"type": "MedianPruner", "n_warmup_steps": 1},
        },
    )
    assert type(pruner) is optuna.pruners.PatientPruner
    assert pruner._patience == 2
    assert type(pruner._wrapped_pruner) is optuna.pruners.MedianPruner
    assert pruner._wrapped_pruner._n_warmup_steps == 1
    sampler = Tuner.optuna_object(
        "sampler",
        {"type": "GridSampler", "search_space": {"learning_rate": [1e-4, 2e-4]}},
    )
    study = optuna.create_study(sampler=sampler)
    for _ in range(3):
        assert study.ask().suggest_float("learning_rate", 1e-4, 5e-4) in (1e-4, 2e-4)


@pytest.mark.parametrize(
    "kind, block, refusal",
    [
        ("sampler", "RandomSampler", "tuning_args.sampler needs a `type`"),
        ("sampler", {"seed": 7}, "tuning_args.sampler needs a `type`"),
        (
            "sampler",
            {"type": "RandomSamplr"},
            "tuning_args.sampler's type 'RandomSamplr' isn't one of optuna's samplers",
        ),
        (
            "sampler",
            {"type": "MedianPruner"},
            "tuning_args.sampler's type 'MedianPruner' isn't one of optuna's samplers",
        ),
        (
            "pruner",
            {"type": "BasePruner"},
            "tuning_args.pruner's type 'BasePruner' isn't one of optuna's pruners",
        ),
        (
            "pruner",
            {"type": "PatientPruner", "patience": 1, "wrapped_pruner": {"type": "Med"}},
            "tuning_args.pruner.wrapped_pruner's type 'Med' isn't one of optuna's",
        ),
    ],
    ids=["a-bare-name", "no-type", "a-typo", "a-pruner", "abstract", "within"],
)
def test_a_block_naming_no_optuna_sampler_or_pruner_is_refused(kind, block, refusal):
    with pytest.raises(ValueError, match=re.escape(refusal)):
        Tuner.optuna_object(kind, block)


@pytest.mark.parametrize(
    "kind, some",
    [
        ("sampler", {"GridSampler", "NSGAIISampler", "RandomSampler", "TPESampler"}),
        ("pruner", {"HyperbandPruner", "MedianPruner", "NopPruner", "PatientPruner"}),
    ],
)
def test_a_refused_type_is_told_the_ones_optuna_has(kind, some):
    """in order, which isn't the order optuna's samplers are imported in, and
    without the base classes, which can't be built"""
    with pytest.raises(ValueError) as refused:
        Tuner.optuna_object(kind, {"type": "Nothing"})
    named = str(refused.value).rpartition(": ")[2].split(", ")
    assert some <= set(named) and named == sorted(named)
    assert not {"BaseSampler", "BasePruner"} & set(named)


def test_a_class_of_optunas_samplers_that_isnt_a_sampler_is_refused(monkeypatch):
    """as optuna 3's `optuna.samplers.IntersectionSearchSpace` would be, which
    optuna would otherwise fail on once the search began"""
    monkeypatch.setattr(
        optuna.samplers, "SearchSpace", type("SearchSpace", (), {}), raising=False
    )
    with pytest.raises(ValueError, match="'SearchSpace' isn't one of optuna's"):
        Tuner.optuna_object("sampler", {"type": "SearchSpace"})


def unsearched(**_):
    """stands in for hf's search where `Tuner.train` must fail first"""
    pytest.fail("the search began")


@pytest.mark.parametrize(
    "blocks, error, match",
    [
        ({"sampler": {"type": "TPESamplr"}}, ValueError, "TPESamplr"),
        (
            {"pruner": {"type": "HyperbandPruner", "n_warmup_steps": 2}},
            TypeError,
            "n_warmup_steps",
        ),
    ],
    ids=["an-unknown-type", "an-argument-it-lacks"],
)
def test_a_block_optuna_cant_build_fails_before_the_search(
    blocks, error, match, processed, tmp_path, monkeypatch
):
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 2}
    tuner = tuner_with(processed, tmp_path, tuning_args | blocks)
    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", unsearched)
    with pytest.raises(error, match=match):
        tuner.train()


def test_prune_warmup_evals_is_refused_beside_a_pruner_block(
    processed, tmp_path, monkeypatch
):
    """it stands for a `MedianPruner` that waits, so the two name two pruners"""
    tuning_args = {
        "direction": "minimize",
        "backend": "optuna",
        "n_trials": 2,
        "prune_warmup_evals": 3,
        "pruner": {"type": "PercentilePruner", "percentile": 25.0},
    }
    tuner = tuner_with(processed, tmp_path, tuning_args)
    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", unsearched)
    with pytest.raises(ValueError, match="prune_warmup_evals"):
        tuner.train()


@pytest.mark.slow
def test_a_real_search_samples_and_prunes_with_the_configured_optuna_objects(
    processed, tmp_path, monkeypatch
):
    """
    the study hf creates holds them, and the grid's one point, in a float's
    range, which no other sampler would draw, is what the final model trains
    with
    """
    studies = recorded_studies(monkeypatch)
    tuning_args = {
        "direction": "minimize",
        "backend": "optuna",
        "n_trials": 1,
        "hp_space": {"weight_decay": {"type": "float", "low": 0.0, "high": 0.1}},
        "sampler": {"type": "GridSampler", "search_space": {"weight_decay": [0.0625]}},
        "pruner": {
            "type": "PatientPruner",
            "patience": 1,
            "wrapped_pruner": {"type": "MedianPruner"},
        },
    }
    tuner = tuner_with(processed, tmp_path, tuning_args)
    tuner.train()
    [study] = studies
    assert type(study.sampler) is optuna.samplers.GridSampler
    assert type(study.pruner) is optuna.pruners.PatientPruner
    assert [trial.params for trial in study.trials] == [{"weight_decay": 0.0625}]
    assert tuner.trainer.args.weight_decay == 0.0625
    assert (tmp_path / "out" / "mdl-test-run" / "config.json").is_file()


@pytest.mark.slow
@pytest.mark.parametrize(
    "schedule, steps",
    [
        # two epochs, each evaluated at its end; without `eval_steps`, hf leaves
        # `state.eval_steps` at its default of 500, so both, a few steps in,
        # were reported as 0, and optuna kept the first alone
        (
            [
                "training_args.eval_strategy=epoch",
                "~training_args.eval_steps",
                "training_args.num_train_epochs=2",
                "~training_args.max_steps",
                "training_args.per_device_train_batch_size=64",
            ],
            [1, 2],
        ),
        # five steps, evaluated every two and at the end, off that grid, where
        # the global step over `eval_steps` gave 2 again, and optuna dropped it
        (
            [
                "training_args.eval_strategy=steps",
                "training_args.eval_steps=2",
                "training_args.max_steps=5",
            ],
            [1, 2, 3],
        ),
    ],
    ids=["epoch", "steps"],
)
def test_a_real_trial_reports_its_evaluations_to_optuna_by_number(
    schedule, steps, processed, tmp_path, monkeypatch
):
    """the steps at which optuna's pruner compares trials"""
    studies = recorded_studies(monkeypatch)
    tuning_args = {
        "direction": "minimize",
        "backend": "optuna",
        "n_trials": 1,
        "hp_space": {"weight_decay": {"type": "categorical", "choices": [0.0]}},
    }
    tuner_with(processed, tmp_path, tuning_args, overrides=schedule).train()
    [study] = studies
    [trial] = study.trials
    assert sorted(trial.intermediate_values) == steps


@pytest.mark.parametrize("how", ["absent", "empty"])
def test_without_a_space_the_search_samples_the_default_one(
    how, processed, tmp_path, monkeypatch
):
    """the learning rate and gradient accumulation, as before `hp_space` could
    be set -- whether the key is left out or left empty"""
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 1}
    if how == "empty":
        tuning_args["hp_space"] = None
    searched = searched_with(tuner_with(processed, tmp_path, tuning_args), monkeypatch)
    study = optuna.create_study(direction="minimize")
    for _ in range(5):
        trial = study.ask()
        space = searched["hp_space"](trial)
        assert set(space) == set(DEFAULT_HP_SPACE)
        assert 1e-4 <= space["learning_rate"] <= 5e-4
        assert space["gradient_accumulation_steps"] in (1, 2, 3)
        assert trial.distributions["learning_rate"].log


def test_the_best_trials_hyperparameters_train_the_model_it_saves(
    processed, tmp_path, monkeypatch
):
    """set on hf's arguments before the final training, which then saves the
    model under mdl-<run_name>, beside the merged config as -tuning.yaml"""
    tuner = tuner_with(
        processed,
        tmp_path,
        {"direction": "minimize", "backend": "optuna", "n_trials": 1},
        overrides=["n_epochs=2"],
    )
    best = BestRun(
        run_id="1",
        objective=1.5,
        hyperparameters={"learning_rate": 3.3e-4, "gradient_accumulation_steps": 2},
    )
    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", lambda **_: best)
    trained_with = []
    monkeypatch.setattr(
        tuner.trainer,
        "train",
        lambda **_: trained_with.append(
            (
                tuner.trainer.args.learning_rate,
                tuner.trainer.args.gradient_accumulation_steps,
            )
        ),
    )
    tuner.train()
    assert trained_with == [(3.3e-4, 2)]
    assert (tmp_path / "out" / "mdl-test-run" / "config.json").is_file()
    saved = OmegaConf.load(tmp_path / "out" / "mdl-test-run-tuning.yaml")
    assert saved == tuner.cfg and saved.n_epochs == 2


@pytest.mark.parametrize("saves", [True, False], ids=["saving", "other"])
def test_only_the_process_that_saves_writes_the_tuned_model_and_its_config(
    saves, processed, tmp_path, monkeypatch
):
    """across processes (`torchrun`), each holds the same model, which every one
    used to save, over the others; now the one hf saves checkpoints from does"""
    tuner = tuner_with(
        processed, tmp_path, {"direction": "minimize", "backend": "optuna"}
    )
    best = BestRun(run_id="1", objective=1.0, hyperparameters={})
    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", lambda **_: best)
    monkeypatch.setattr(tuner.trainer, "train", lambda **_: None)
    monkeypatch.setattr(TrainingArguments, "should_save", property(lambda _: saves))
    tuner.train()
    assert (tmp_path / "out" / "mdl-test-run").is_dir() == saves
    assert (tmp_path / "out" / "mdl-test-run-tuning.yaml").is_file() == saves


def test_a_process_the_search_hands_no_trial_trains_the_one_shared_with_it(
    processed, tmp_path, monkeypatch
):
    """
    across processes, hf runs the optuna study in the first alone, and hands
    the others None for its best trial, whose hyperparameters they then failed
    to read; the first broadcasts it, and each trains the model with it
    """
    tuner = tuner_with(
        processed, tmp_path, {"direction": "minimize", "backend": "optuna"}
    )
    best = BestRun(run_id="1", objective=1.5, hyperparameters={"learning_rate": 3e-4})
    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", lambda **_: None)
    broadcast = []

    def receive(objects, src):  # as a process other than the first does
        broadcast.append((list(objects), src))
        objects[0] = SearchEnded(best)

    monkeypatch.setattr(t.distributed, "broadcast_object_list", receive)
    monkeypatch.setattr(TrainingArguments, "world_size", property(lambda _: 2))
    trained_with = []
    monkeypatch.setattr(
        tuner.trainer,
        "train",
        lambda **_: trained_with.append(tuner.trainer.args.learning_rate),
    )
    tuner.train()
    [([offered], src)] = broadcast
    assert type(offered) is SearchEnded and offered.best_trial is None and src == 0
    assert trained_with == [3e-4]


def as_process(monkeypatch, index: int) -> None:
    """has `TrainingArguments` report process `index` of two under `torchrun`,
    one that saves nothing"""
    for name, value in {
        "world_size": 2,
        "process_index": index,
        "parallel_mode": ParallelMode.DISTRIBUTED,
        "should_save": False,
    }.items():
        monkeypatch.setattr(TrainingArguments, name, property(lambda _, v=value: v))


def trained_by_hf(monkeypatch) -> list:
    """the trials hf's own `Trainer.train` is handed from here on (None for the
    model trained with the best), each trained to an objective of 1.0 at once"""
    trained = []

    def train(self, resume_from_checkpoint=None, trial=None, **kwargs):
        trained.append(trial)
        self.objective = 1.0

    monkeypatch.setattr(transformers.Trainer, "train", train)
    return trained


def test_hfs_loop_in_another_process_ends_when_the_firsts_study_does(
    processed, tmp_path, monkeypatch
):
    """
    hf keeps each process but the first in a loop over `n_trials`, awaiting each
    trial from the first, whose study a `GridSampler` (or a `timeout`) can end
    sooner; the first then hands on its best trial, in a `SearchEnded`, which
    arrived in place of a trial, with no `suggest_*` for the search space to
    call. Now the process leaves the loop with it, and trains the model with it
    """
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 3}
    tuner = tuner_with(processed, tmp_path, tuning_args)
    as_process(monkeypatch, 1)
    params = {"learning_rate": 2e-4, "gradient_accumulation_steps": 1}
    first = optuna.trial.FixedTrial(params, 0)
    best = BestRun(run_id="0", objective=1.0, hyperparameters=params)
    handed = iter([first, SearchEnded(best)])  # as the first process sends them

    def receive(objects, src):
        objects[0] = next(handed)

    monkeypatch.setattr(t.distributed, "broadcast_object_list", receive)
    trained = trained_by_hf(monkeypatch)
    tuner.train()
    assert trained == [first, None]
    assert next(handed, "nothing more") == "nothing more"
    assert tuner.trainer.args.learning_rate == 2e-4
    # unset, as hf unsets it after a search that returns: checkpoints taken with
    # it set skip `store_flos`, a collective the first process would wait in alone
    assert tuner.trainer.hp_search_backend is None


def test_the_first_process_hands_the_others_its_best_trial_once_its_study_ends(
    processed, tmp_path, monkeypatch
):
    """hf's own study, run as the first process, of a grid of one point, which
    ends it after one of `n_trials`' three: that trial goes out for the others
    to train, then the best trial, once, in a `SearchEnded`"""
    tuning_args = {
        "direction": "minimize",
        "backend": "optuna",
        "n_trials": 3,
        "hp_space": {"weight_decay": {"type": "categorical", "choices": [0.0, 0.1]}},
        "sampler": {"type": "GridSampler", "search_space": {"weight_decay": [0.1]}},
    }
    tuner = tuner_with(processed, tmp_path, tuning_args)
    as_process(monkeypatch, 0)
    sent = []
    monkeypatch.setattr(
        t.distributed,
        "broadcast_object_list",
        lambda objects, src: sent.extend(objects),
    )
    trained = trained_by_hf(monkeypatch)
    tuner.train()
    fixed, ended = sent
    # what another process draws from the trial it's handed
    assert Tuner.optuna_hp_space(fixed, tuning_args["hp_space"]) == {
        "weight_decay": 0.1
    }
    assert type(ended) is SearchEnded
    assert ended.best_trial.hyperparameters == {"weight_decay": 0.1}
    assert len(trained) == 2 and trained[-1] is None
    assert tuner.trainer.args.weight_decay == 0.1


def test_tuning_verbosely_summarizes_the_tuned_model(processed, tmp_path, monkeypatch):
    tuner = tuner_with(
        processed,
        tmp_path,
        {"direction": "minimize", "backend": "optuna", "n_trials": 1},
    )
    best = BestRun(run_id="1", objective=1.0, hyperparameters={})
    monkeypatch.setattr(tuner.trainer, "hyperparameter_search", lambda **_: best)
    monkeypatch.setattr(tuner.trainer, "train", lambda **_: None)
    summaries = []
    monkeypatch.setattr(
        tuner.logger, "summarize_trained_model", lambda **kw: summaries.append(kw)
    )
    tuner.train()
    assert summaries == []
    tuner.train(verbose=True)
    [summary] = summaries
    lookup = tuner.tkzr_cfg.lookup
    assert summary["model"] is tuner.trainer.model
    assert summary["bos_token_id"] == lookup["BOS"]
    assert summary["reverse"] == {v: k for k, v in lookup.items()}


def test_optuna_hp_space_samples_an_int_on_its_step():
    study = optuna.create_study(direction="minimize")
    hp_space = {"warmup_steps": {"type": "int", "low": 1, "high": 9, "step": 4}}
    seen = {
        Tuner.optuna_hp_space(study.ask(), hp_space)["warmup_steps"] for _ in range(30)
    }
    assert seen <= {1, 5, 9} and len(seen) > 1


@pytest.mark.slow
def test_a_real_search_trains_the_final_model_with_hyperparameters_from_the_space(
    processed, tmp_path
):
    """two optuna trials over a categorical and an int field, then the final
    training, which runs with the best trial's choices"""
    hp_space = {
        "lr_scheduler_type": {"type": "categorical", "choices": ["constant", "cosine"]},
        "warmup_steps": {"type": "int", "low": 1, "high": 3},
    }
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 2}
    tuner = tuner_with(processed, tmp_path, tuning_args | {"hp_space": hp_space})
    tuner.train()
    args = tuner.trainer.args
    assert args.lr_scheduler_type in ("constant", "cosine")
    assert args.warmup_steps in (1, 2, 3)
    assert (tmp_path / "out" / "mdl-test-run" / "config.json").is_file()


# ----------------------------------------------------- pruning trial checkpoints


@pytest.mark.parametrize("prune", [True, False])
def test_trial_checkpoints_are_pruned_only_when_asked(prune, processed, tmp_path):
    tuner = tuner_with(
        processed,
        tmp_path,
        base_training_cfg()["tuning_args"],
        prune_trial_checkpoints=prune,
    )
    callbacks = tuner.trainer.callback_handler.callbacks
    assert sum(isinstance(cb, _PruneTrialCheckpoints) for cb in callbacks) == prune


def test_pruning_deletes_every_trials_checkpoints_and_nothing_else(tmp_path):
    """the final model's own checkpoints, outside `run-*`, and whatever else the
    output home holds, stay"""
    for d in ("run-0/checkpoint-2", "run-1/checkpoint-4", "checkpoint-6", "mdl-x"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "model.safetensors").touch()
    _PruneTrialCheckpoints(tmp_path).on_train_end(None, None, None)
    assert sorted(
        str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_dir()
    ) == ["checkpoint-6", "mdl-x", "run-0", "run-1"]


@pytest.mark.slow
@pytest.mark.parametrize("prune", [True, False])
def test_a_real_search_leaves_its_trials_checkpoints_only_unpruned(
    prune, processed, tmp_path
):
    tuning_args = {"direction": "minimize", "backend": "optuna", "n_trials": 1}
    tuner = tuner_with(
        processed,
        tmp_path,
        tuning_args,
        overrides=["training_args.save_strategy=steps", "training_args.save_steps=2"],
        prune_trial_checkpoints=prune,
    )
    tuner.train()
    out = tmp_path / "out"
    assert bool(list(out.glob("run-*/checkpoint-*"))) is not prune
    assert (out / "mdl-test-run" / "config.json").is_file()
