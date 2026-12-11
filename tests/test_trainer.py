#!/usr/bin/env python3

"""tests for cotorra.trainer.Trainer"""

import collections
import contextlib
import math
import os
import pathlib
import shutil

import pytest
import torch as t
from helpers import TINY_MODEL_ARGS, base_training_cfg, default_cfg, write_cfg
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, TrainingArguments
from transformers.trainer_utils import BestRun

import cotorra.trainer
from cotorra.loader import Loader
from cotorra.model import HEADS
from cotorra.trainer import SearchEnded, TokenBudgetBatches, Trainer, row_lengths
from cotorra.tuner import Tuner


def test_model_init_wires_vocab_and_special_tokens_from_tokenizer(built_trainer):
    cfg = built_trainer.model.config
    tkzr = built_trainer.tkzr_cfg
    assert cfg.vocab_size == len(tkzr.lookup)
    assert cfg.bos_token_id == tkzr.lookup["BOS"]
    assert cfg.eos_token_id == tkzr.lookup["EOS"]
    assert cfg.hidden_size == 32  # from the tiny test model preset


def test_run_name_comes_from_cfg(built_trainer):
    assert built_trainer.run_name == "test-run"


def test_custom_loss_is_wired_into_the_hf_trainer_by_default(built_trainer):
    assert built_trainer.loss is not None
    assert built_trainer.trainer.compute_loss_func is built_trainer.loss


def test_custom_loss_is_disabled_when_cfg_says_so(processed, tmp_path_factory):
    cfg = base_training_cfg(custom_loss=False)
    cfg_path = write_cfg(
        tmp_path_factory.mktemp("no-custom-loss") / "training.yaml", cfg
    )
    out = tmp_path_factory.mktemp("no-custom-loss-output")
    trainer = Trainer(
        training_cfg=cfg_path, processed_data_home=processed, output_home=out
    )
    assert trainer.loss is None
    assert trainer.trainer.compute_loss_func is None


def test_collate_fn_adds_time_based_position_ids_when_configured(built_trainer):
    batch = [
        {"input_ids": t.arange(4), "s_elapsed": t.tensor([0.0, 300.0, 600.0, 900.0])},
        {
            "input_ids": t.arange(4, 8),
            "s_elapsed": t.tensor([0.0, 150.0, 300.0, 450.0]),
        },
    ]
    out = built_trainer.collate_fn(batch)
    assert set(out.keys()) == {"input_ids", "labels", "position_ids", "attention_mask"}
    assert t.equal(out["labels"], out["input_ids"])
    assert t.equal(out["attention_mask"], t.ones_like(out["input_ids"]))

    sec_per_pos_id = built_trainer.cfg.time_based_rope.sec_per_pos_id
    expected = t.stack([b["s_elapsed"] for b in batch]) / sec_per_pos_id
    expected += t.arange(4)
    assert t.allclose(out["position_ids"], expected)


def test_collate_fn_omits_position_ids_without_time_based_rope(
    processed, tmp_path_factory
):
    cfg = base_training_cfg()
    del cfg["time_based_rope"]
    cfg_path = write_cfg(tmp_path_factory.mktemp("no-rope") / "training.yaml", cfg)
    out_home = tmp_path_factory.mktemp("no-rope-output")
    trainer = Trainer(
        training_cfg=cfg_path, processed_data_home=processed, output_home=out_home
    )

    batch = [{"input_ids": t.arange(4)}, {"input_ids": t.arange(4, 8)}]
    out = trainer.collate_fn(batch)
    assert set(out.keys()) == {"input_ids", "labels"}
    assert t.equal(out["labels"], out["input_ids"])


def test_model_init_builds_a_fresh_model_each_call(built_trainer):
    """`model_init` is handed to HF Trainer, which re-calls it per tuning trial"""
    first, second = built_trainer.model_init(), built_trainer.model_init()
    assert first is not second
    assert first.config.vocab_size == second.config.vocab_size


def test_constructor_kwargs_reach_the_loader(processed, tmp_path_factory):
    """
    `Trainer.__init__` hands `Loader` its own merged `self.cfg`, so a
    `max_seq_len` (or any other loader-relevant) override passed as a keyword
    argument applies to the data it trains on too. It used to hand over the
    config *file*, and the override silently applied to the trainer alone
    """
    cfg_path = write_cfg(
        tmp_path_factory.mktemp("kwarg-split") / "training.yaml",
        base_training_cfg(max_seq_len=16),
    )
    out = tmp_path_factory.mktemp("kwarg-split-output")
    trainer = Trainer(
        training_cfg=cfg_path,
        processed_data_home=processed,
        output_home=out,
        max_seq_len=8,
    )

    assert trainer.cfg.max_seq_len == 8
    assert trainer.loader.cfg.max_seq_len == 8
    assert trainer.trainer.train_dataset[0]["input_ids"].shape == (8,)


@pytest.mark.slow
def test_train_saves_a_reloadable_model_and_training_config(
    processed, tmp_path_factory
):
    cfg_path = write_cfg(
        tmp_path_factory.mktemp("train-cfg") / "training.yaml", base_training_cfg()
    )
    out = tmp_path_factory.mktemp("train-output")
    trainer = Trainer(
        training_cfg=cfg_path, processed_data_home=processed, output_home=out
    )

    trainer.train()

    model_dir = out / f"mdl-{trainer.run_name}"
    assert model_dir.is_dir()
    assert (model_dir / "config.json").is_file()

    saved_cfg = OmegaConf.load(out / f"mdl-{trainer.run_name}-training.yaml")
    assert saved_cfg.max_seq_len == 16

    reloaded = AutoModelForCausalLM.from_pretrained(model_dir)
    sample = t.tensor(
        [[trainer.tkzr_cfg.lookup["BOS"], trainer.tkzr_cfg.lookup["EOS"]]]
    )
    logits = reloaded(sample).logits
    assert logits.shape == (1, 2, len(trainer.tkzr_cfg.lookup))
    assert t.isfinite(logits).all()


@pytest.mark.slow
def test_train_resume_from_checkpoint_falls_back_when_none_exists(
    processed, tmp_path_factory
):
    """training_args disables checkpointing in the fast test config, so
    resume_from_checkpoint=True should hit Trainer's except-and-retry path
    rather than raising -- pinning the "safe to pass unconditionally" claim"""
    cfg_path = write_cfg(
        tmp_path_factory.mktemp("resume-cfg") / "training.yaml", base_training_cfg()
    )
    out = tmp_path_factory.mktemp("resume-output")
    trainer = Trainer(
        training_cfg=cfg_path, processed_data_home=processed, output_home=out
    )

    trainer.train(resume_from_checkpoint=True)

    assert (out / f"mdl-{trainer.run_name}").is_dir()


def test_shipped_default_config_keeps_unused_columns():
    """
    HF's `Trainer` drops any dataset column its model's `forward` does not
    name, which would take `s_elapsed` with it; the shipped default has to
    turn that off or time-based RoPE silently loses its position ids
    """
    training_args = default_cfg("cotorra", "training")["training_args"]
    assert training_args["remove_unused_columns"] is False


def test_train_dataloader_batches_carry_time_based_position_ids(built_trainer):
    """
    the end-to-end version of the above: what the model actually receives once
    HF has built the dataloader around `collate_fn`
    """
    assert built_trainer.trainer.args.remove_unused_columns is False
    batch = next(iter(built_trainer.trainer.get_train_dataloader()))
    assert set(batch.keys()) == {
        "input_ids",
        "labels",
        "position_ids",
        "attention_mask",
    }
    assert batch["position_ids"].shape == batch["input_ids"].shape


def test_removing_unused_columns_starves_the_collator_of_s_elapsed(
    processed, tmp_path_factory
):
    """why the default has to be `false`, demonstrated rather than asserted"""
    cfg = base_training_cfg()
    cfg["training_args"]["remove_unused_columns"] = True
    cfg_path = write_cfg(tmp_path_factory.mktemp("drop-columns") / "training.yaml", cfg)
    trainer = Trainer(
        training_cfg=cfg_path,
        processed_data_home=processed,
        output_home=tmp_path_factory.mktemp("drop-columns-output"),
    )

    with pytest.raises(KeyError, match="s_elapsed"):
        next(iter(trainer.trainer.get_train_dataloader()))


def test_balanced_toi_loss_runs_through_the_trainers_custom_loss(
    processed, tmp_path_factory
):
    """as the shipped default configures it, fed the trainer's own batches"""
    cfg = base_training_cfg()
    assert "balanced_toi_loss" in cfg
    home = tmp_path_factory.mktemp("balanced-toi")
    trainer = Trainer(
        training_cfg=write_cfg(home / "training.yaml", cfg),
        processed_data_home=processed,
        output_home=home / "out",
    )
    mdl = trainer.model_init()
    batch = trainer.collate_fn([trainer.trainer.train_dataset[i] for i in range(2)])
    loss = trainer.trainer.compute_loss(mdl, batch)
    loss.backward()
    assert t.isfinite(loss)
    assert all(p.grad is not None for p in mdl.parameters() if p.requires_grad)


@pytest.mark.parametrize("custom_loss", [True, False])
def test_label_weighted_loss_is_deprecated_but_still_honored(
    processed, tmp_path, custom_loss
):
    """configs that use it train as they always did, with a warning pointing at
    `balanced_toi_loss`; a FutureWarning, so a `cotorra train` run shows it"""
    cfg = base_training_cfg(custom_loss=custom_loss)
    cfg["label_weighted_loss"] = {
        "tokens_of_interest": cfg["tokens_of_interest"],
        "toi_weight": 20.0,
    }
    with pytest.warns(FutureWarning, match="`label_weighted_loss` is deprecated"):
        trainer = Trainer(
            training_cfg=write_cfg(tmp_path / "training.yaml", cfg),
            processed_data_home=processed,
            output_home=tmp_path / "out",
        )
    if custom_loss:
        assert trainer.loss.__self__.weights.max().item() == 20.0


def test_a_config_without_it_draws_no_deprecation_warning(processed, tmp_path):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        Trainer(
            training_cfg=write_cfg(tmp_path / "training.yaml", base_training_cfg()),
            processed_data_home=processed,
            output_home=tmp_path / "out",
        )


def test_overrides_reach_the_loader_as_well_as_the_trainer(
    processed, session_training_cfg_path, tmp_path
):
    """
    the loader does the chunking and picks the columns the config asks for, so
    it gets the trainer's merged config rather than re-reading the file, which
    would miss the overrides: a shorter `max_seq_len` would go unused, and the
    collate function would look for no `s_elapsed` the loader still kept
    """
    trainer = Trainer(
        training_cfg=session_training_cfg_path,
        processed_data_home=processed,
        output_home=tmp_path / "out",
        overrides=["max_seq_len=8", "~time_based_rope"],
    )
    assert trainer.loader.cfg == trainer.cfg
    assert len(trainer.trainer.train_dataset[0]["input_ids"]) == 8
    assert "s_elapsed" not in trainer.loader.dataset["train"].column_names
    assert "position_ids" not in trainer.collate_fn([trainer.trainer.train_dataset[0]])


def test_every_objective_trains_on_what_cocoa_and_the_loader_produce(
    processed_with_end_times, tmp_path
):
    """
    next token plus all three secondary heads -- time to event, a mixture
    time-to-next-token head, and discharge disposition -- on the columns cocoa
    and the loader actually produce: same-timestamp tokens arrive as exact zero
    gaps, every packed chunk carries disposition targets, and the trainer's own
    batches reach every head
    """
    cfg = base_training_cfg()
    del cfg["time_based_rope"]
    cfg["tte_objective"] = {"weight": 1.0}
    cfg["tnt_objective"] = {"weight": 1.0, "mixture_components": 3}
    cfg["disposition_objective"] = {}
    trainer = Trainer(
        training_cfg=write_cfg(tmp_path / "training.yaml", cfg),
        processed_data_home=processed_with_end_times,
        output_home=tmp_path / "out",
    )
    assert trainer.loader.dataset["train"].column_names == [
        "input_ids",
        "hours_to_end_time",
        "hours_to_next_token",
        "disposition",
    ]
    # the inference tables carry the end times too, but only the context is read
    for ds_ in trainer.loader.for_inference.values():
        assert ds_.column_names == ["subject_id", "input_ids"]

    mdl = trainer.model_init()
    assert list(mdl.heads) == ["tte", "tnt", "disposition"]
    batch = trainer.collate_fn([trainer.trainer.train_dataset[i] for i in range(8)])
    gaps = batch["hours_to_next_token"]
    assert (gaps == 0).any() and (gaps > 0).any()  # contiguous events, and not
    # a record's disposition token sits near its end, so a few short chunks may
    # all fall before it; across the packed set, both kinds of target occur
    dispositions = t.cat([eg["disposition"] for eg in trainer.trainer.train_dataset])
    assert (dispositions >= 0).any() and (dispositions == -100).any()

    loss = trainer.trainer.compute_loss(mdl, batch)
    loss.backward()
    assert t.isfinite(loss)
    assert all(p.grad is not None for p in mdl.parameters() if p.requires_grad)
    for head in mdl.heads.values():
        assert max(p.grad.abs().max().item() for p in head.parameters()) > 0


@pytest.mark.parametrize(
    "name", [name for name, head in HEADS.items() if head.target_weight]
)
def test_a_per_record_objective_trains_and_evaluates_on_what_cocoa_produces(
    name, processed_with_end_times, tmp_path
):
    """
    `per_record` set by an override, as the cli passes one: the loader weights
    each record, the collator batches the weights beside the target, and both
    training's loss and evaluation's reach the head
    """
    trainer = Trainer(
        training_cfg=write_cfg(
            tmp_path / "training.yaml", base_training_cfg(**{f"{name}_objective": {}})
        ),
        processed_data_home=processed_with_end_times,
        output_home=tmp_path / "out",
        overrides=[f"{name}_objective.per_record=true"],
    )
    assert trainer.head_options[name]["per_record"] is True
    assert trainer.loader.dataset["train"].column_names[-1] == (
        HEADS[name].target_weight
    )

    mdl = trainer.model_init()
    assert mdl.heads[name].per_record
    batch = trainer.collate_fn([trainer.trainer.train_dataset[i] for i in range(8)])
    loss = trainer.trainer.compute_loss(mdl, batch)
    loss.backward()
    assert t.isfinite(loss)
    assert max(p.grad.abs().max().item() for p in mdl.heads[name].parameters()) > 0
    assert math.isfinite(trainer.trainer.evaluate()[f"eval_{name}_loss"])


def test_the_custom_loss_is_averaged_over_gradient_accumulation(
    built_trainer, monkeypatch
):
    """hf leaves that to a custom loss, and a per-batch mean doesn't do it; only
    in training, so evaluation's loss is the batch's own"""
    trainer = built_trainer.trainer
    mdl = built_trainer.model_init()
    batch = built_trainer.collate_fn([trainer.train_dataset[i] for i in range(2)])
    monkeypatch.setattr(
        trainer, "current_gradient_accumulation_steps", 3, raising=False
    )
    with t.no_grad():
        training = trainer.compute_loss(mdl.train(), batch)
        evaluating = trainer.compute_loss(mdl.eval(), batch)
    assert training.item() == pytest.approx(evaluating.item() / 3, rel=1e-5)


def test_training_logs_each_terms_mean_since_the_last_log(built_trainer):
    """beside hf's `loss`, which averages the steps since its last log; each
    batch weighted by its rows, and none of evaluation's mixed in"""
    trainer = built_trainer.trainer
    mdl = built_trainer.model_init()
    batches = [
        built_trainer.collate_fn([trainer.train_dataset[i] for i in rows])
        for rows in ([0, 1], [2, 3, 4])
    ]
    trainer.reset_terms("train")
    x_ents = list()
    with t.no_grad():
        trainer.compute_loss(mdl.eval(), batches[0])
        for batch in batches:
            _, outputs = trainer.compute_loss(mdl.train(), batch, return_outputs=True)
            x_ents.append(
                built_trainer.loss.__self__.x_ent_loss(outputs, batch["labels"])
            )
    trainer.log({"loss": 0.0})
    logged = trainer.state.log_history[-1]
    assert {"x_ent_loss", "balanced_toi_loss", "quantile_token_loss"} <= set(logged)
    assert logged["x_ent_loss"] == pytest.approx(
        ((2 * x_ents[0] + 3 * x_ents[1]) / 5).item(), rel=1e-5
    )
    trainer.log({"loss": 0.0})  # reported, and so reset
    assert "x_ent_loss" not in trainer.state.log_history[-1]


def test_evaluation_reports_each_terms_mean_over_the_whole_eval_set(
    processed, tmp_path_factory
):
    """weighted by rows as hf weights `eval_loss` -- here over a short last
    batch -- so the weighted terms add up to it"""
    cfg = base_training_cfg()
    trainer = Trainer(
        training_cfg=write_cfg(
            tmp_path_factory.mktemp("eval-terms") / "training.yaml", cfg
        ),
        processed_data_home=processed,
        output_home=tmp_path_factory.mktemp("eval-terms-output"),
    )
    # the eval set's length follows the synthetic data (and the cocoa collating
    # it), so pick a batch size that leaves its last batch short
    n = len(trainer.trainer.eval_dataset)
    trainer.trainer.args.per_device_eval_batch_size = next(
        b for b in range(5, n) if n % b
    )
    metrics = trainer.trainer.evaluate()
    assert metrics["eval_loss"] == pytest.approx(
        metrics["eval_x_ent_loss"]
        + cfg["balanced_toi_loss"]["bce_weight"] * metrics["eval_balanced_toi_loss"]
        + cfg["quantile_token_loss"]["qt_weight"] * metrics["eval_quantile_token_loss"],
        rel=1e-5,
    )
    assert "x_ent_loss" not in trainer.trainer.state.log_history[-1]
    assert (
        trainer.trainer.state.log_history[-1]["eval_x_ent_loss"]
        == (metrics["eval_x_ent_loss"])
    )


@pytest.mark.slow
def test_accumulated_batches_step_as_one_batch_of_their_size(tmp_path):
    """
    two accumulated batches of two take the same optimizer step as one batch of
    four -- with the custom loss as with hf's own. Plain sgd, since adam's first
    step barely depends on the gradient's scale and would hide a sum
    """
    import copy

    from helpers import TINY_MODEL_ARGS
    from transformers import AutoConfig, TrainingArguments

    from cotorra.trainer import TrainerWithCustomLoss

    t.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        AutoConfig.for_model("llama", vocab_size=64, **TINY_MODEL_ARGS)
    )
    data = [{"input_ids": t.randint(3, 63, (8,))} for _ in range(4)]

    def collate(rows):
        ids = t.stack([r["input_ids"] for r in rows])
        return {"input_ids": ids, "labels": ids}

    def x_ent(outputs, labels, **kwargs):
        logits = outputs.get("logits")[:, :-1]
        return t.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1)
        )

    def one_step(batch_size, accumulate, loss_func):
        mdl = copy.deepcopy(model)
        TrainerWithCustomLoss(
            model=mdl,
            data_collator=collate,
            compute_loss_func=loss_func,
            train_dataset=data,
            args=TrainingArguments(
                output_dir=str(tmp_path),
                max_steps=1,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=accumulate,
                optim="sgd",
                learning_rate=0.5,
                lr_scheduler_type="constant",
                max_grad_norm=1e9,
                report_to="none",
                save_strategy="no",
                logging_strategy="no",
                disable_tqdm=True,
                use_cpu=True,
                remove_unused_columns=False,
            ),
        ).train()
        return t.cat([p.detach().flatten() for p in mdl.parameters()])

    for loss_func in (x_ent, None):
        whole, accumulated = one_step(4, 1, loss_func), one_step(2, 2, loss_func)
        assert t.allclose(whole, accumulated, atol=1e-6), loss_func


@pytest.mark.slow
def test_a_heads_term_accumulates_as_hfs_own_term_does(tmp_path):
    """
    without a custom loss, hf sums the lm's token losses over the step's
    `num_items_in_batch` and skips its own division over the accumulated
    batches; a head's mean added to that as it was counted once per batch, its
    weight multiplied by `gradient_accumulation_steps` in training (and by the
    processes under ddp) but not in evaluation. Two accumulated batches of two
    still take the step one batch of four does
    """
    import copy

    from helpers import TINY_MODEL_ARGS
    from transformers import AutoConfig

    from cotorra.model import CotorraConfig, head_options
    from cotorra.trainer import TrainerWithCustomLoss

    t.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        CotorraConfig(
            text_config=AutoConfig.for_model("llama", vocab_size=64, **TINY_MODEL_ARGS),
            heads=head_options({"tte_objective": {"weight": 2.0}}, {}),
        )
    )
    data = [
        {"input_ids": t.randint(3, 63, (8,)), "hours_to_end_time": 10 * t.rand(8)}
        for _ in range(4)
    ]

    def collate(rows):
        ids = t.stack([r["input_ids"] for r in rows])
        hours = t.stack([r["hours_to_end_time"] for r in rows])
        return {"input_ids": ids, "labels": ids, "hours_to_end_time": hours}

    def one_step(batch_size, accumulate):
        mdl = copy.deepcopy(model)
        TrainerWithCustomLoss(
            model=mdl,
            data_collator=collate,
            train_dataset=data,
            args=TrainingArguments(
                output_dir=str(tmp_path),
                max_steps=1,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=accumulate,
                optim="sgd",
                learning_rate=0.5,
                lr_scheduler_type="constant",
                max_grad_norm=1e9,
                report_to="none",
                save_strategy="no",
                logging_strategy="no",
                disable_tqdm=True,
                use_cpu=True,
                remove_unused_columns=False,
            ),
        ).train()
        return t.cat([p.detach().flatten() for p in mdl.parameters()])

    assert t.allclose(one_step(4, 1), one_step(2, 2), atol=1e-6)


@pytest.mark.parametrize("stage", [Trainer, Tuner])
def test_a_stage_without_its_directories_is_refused_by_name(stage, tmp_path):
    """both directories default to None, a holdover from when the config named
    them, and leaving one out used to fail inside `pathlib` without saying which"""
    with pytest.raises(TypeError, match=rf"^{stage.__name__} needs `output_home`$"):
        stage(processed_data_home=tmp_path)
    with pytest.raises(
        TypeError, match="needs `processed_data_home` and `output_home`$"
    ):
        stage()


@pytest.mark.parametrize("block", ["absent", "empty"])
def test_the_wandb_block_is_optional(processed, tmp_path, monkeypatch, block):
    """`run_name` fell back on `self.cfg.wandb.get(...)`, evaluated whether or not
    it was needed, so a config without a `wandb` block raised `Missing key
    wandb`, and one left empty -- parsed to None -- failed on `None.get`"""
    cfg = base_training_cfg()
    if block == "absent":
        del cfg["wandb"]
    else:
        cfg["wandb"] = None
    # set, so that monkeypatch restores their absence over what Trainer writes
    monkeypatch.setenv("WANDB_PROJECT", "unset")
    monkeypatch.setenv("WANDB_NAME", "unset")
    trainer = Trainer(
        training_cfg=write_cfg(tmp_path / "training.yaml", cfg),
        processed_data_home=processed,
        output_home=tmp_path,
    )
    assert trainer.run_name == "test-run"
    assert os.environ["WANDB_PROJECT"] == os.environ["WANDB_NAME"] == "cotorra"


def test_custom_loss_is_off_when_the_config_omits_it(processed, tmp_path):
    """the docs give `custom_loss` a default of false, but it was read as
    `self.cfg.custom_loss`, which a config without it raised on"""
    cfg = base_training_cfg()
    del cfg["custom_loss"]
    trainer = Trainer(
        training_cfg=write_cfg(tmp_path / "training.yaml", cfg),
        processed_data_home=processed,
        output_home=tmp_path,
    )
    assert trainer.loss is None
    assert trainer.trainer.compute_loss_func is None


def test_a_custom_loss_can_score_a_batch_without_labels(built_trainer, monkeypatch):
    """the rows weighting the logged terms used to be counted as `len(labels)`,
    which failed on a batch without `labels`, though hf's own custom-loss path
    hands such a batch's loss function `labels=None`"""
    trainer = built_trainer.trainer
    mdl = built_trainer.model_init()
    batch = built_trainer.collate_fn([trainer.train_dataset[i] for i in range(3)])
    del batch["labels"]

    def loss_func(outputs, labels, terms):
        assert labels is None
        terms["mean_logit"] = outputs.logits.mean().detach()
        return outputs.logits.mean()

    monkeypatch.setattr(trainer, "compute_loss_func", loss_func)
    trainer.reset_terms("eval")
    with t.no_grad():
        trainer.compute_loss(mdl.eval(), batch)
    assert trainer.term_weights["eval"] == {"mean_logit": 3}
    assert set(trainer.term_sums["eval"]) == {"mean_logit"}
    trainer.reset_terms("eval")


def reports_to_hp_search(hf, monkeypatch, reports) -> list[tuple[object, int]]:
    """the trials and steps hf's own `_report_to_hp_search` is handed for
    `reports`, the `(trial, global step)` of each evaluation, by the shared
    trainer `hf`, whose count is restored after"""
    seen = []
    monkeypatch.setattr(
        "transformers.Trainer._report_to_hp_search",
        lambda self, trial, step, metrics: seen.append((trial, step)),
    )
    monkeypatch.setattr(hf, "reported_trial", None, raising=False)
    monkeypatch.setattr(hf, "reported_evals", 0, raising=False)
    for trial, step in reports:
        hf._report_to_hp_search(trial, step, {"eval_loss": 1.0})
    return seen


def test_a_trial_reports_each_evaluation_by_its_number(built_trainer, monkeypatch):
    """
    1, 2, 3 for a trial's evaluations, wherever its steps put them, and from 1
    again for the next trial's, so optuna's pruner compares trials at equal
    fractions of their own schedules, however many steps each takes. Divided by
    `state.eval_steps`, the global step repeated itself at hf's closing
    evaluation, off that grid (step 25 here), and under `eval_strategy: epoch`,
    where hf leaves `state.eval_steps` at its default of 500, made each epoch
    of a short run 0
    """
    hf = built_trainer.trainer
    monkeypatch.setattr(hf.state, "eval_steps", 10)
    first, second = object(), object()
    reports = [(first, 10), (first, 20), (first, 25), (second, 30), (second, 60)]
    assert reports_to_hp_search(hf, monkeypatch, reports) == [
        (first, 1),
        (first, 2),
        (first, 3),
        (second, 1),
        (second, 2),
    ]


def test_an_evaluation_before_training_is_reported_as_number_0(
    built_trainer, monkeypatch
):
    """as `eval_on_start` makes, at step 0, which the global step divided by
    `state.eval_steps` made 0 too; those after it are 1, 2, ..."""
    trial = object()
    reports = [(trial, 0), (trial, 10), (trial, 20)]
    seen = reports_to_hp_search(built_trainer.trainer, monkeypatch, reports)
    assert [step for _, step in seen] == [0, 1, 2]


def test_training_outside_a_search_reports_its_step_uncounted(
    built_trainer, monkeypatch
):
    """with no trial, hf reports nothing anyway"""
    hf = built_trainer.trainer
    assert reports_to_hp_search(hf, monkeypatch, [(None, 20)]) == [(None, 20)]
    assert hf.reported_evals == 0


def test_a_search_ended_in_place_of_a_trial_is_raised_rather_than_trained(
    built_trainer,
):
    """as a process other than the first is handed the best trial, in a
    `SearchEnded`, where hf's loop over `n_trials` awaits another trial"""
    ended = SearchEnded(BestRun(run_id="0", objective=1.0, hyperparameters={}))
    with pytest.raises(SearchEnded) as raised:
        built_trainer.trainer.train(resume_from_checkpoint=None, trial=ended)
    assert raised.value is ended


def trainer_with(cfg: dict, processed, tmp_path, **kwargs) -> Trainer:
    """a `Trainer` built from `cfg`, writing under `tmp_path / "out"`"""
    return Trainer(
        training_cfg=write_cfg(tmp_path / "training.yaml", cfg),
        processed_data_home=processed,
        output_home=tmp_path / "out",
        **kwargs,
    )


@pytest.mark.parametrize(
    "block, project, name",
    [
        (
            {"project": "elsewhere", "run_name": "a-wandb-run"},
            "elsewhere",
            "a-wandb-run",
        ),
        ({"project": "elsewhere"}, "elsewhere", "cotorra"),
        ({"run_name": "a-wandb-run"}, "cotorra", "a-wandb-run"),
    ],
    ids=["both", "project-only", "run-name-only"],
)
def test_the_wandb_block_names_the_project_and_run_wandb_records(
    block, project, name, processed, tmp_path, monkeypatch
):
    """through the environment, which hf's wandb callback reads as training
    starts; each key `cotorra` without it"""
    monkeypatch.setenv("WANDB_PROJECT", "unset")
    monkeypatch.setenv("WANDB_NAME", "unset")
    cfg = base_training_cfg()
    cfg["wandb"] = block
    trainer_with(cfg, processed, tmp_path)
    assert (os.environ["WANDB_PROJECT"], os.environ["WANDB_NAME"]) == (project, name)


@pytest.mark.parametrize(
    "names, run_name",
    [
        ({"run_name": "the-run", "wandb": {"run_name": "the-wandb-run"}}, "the-run"),
        ({"wandb": {"run_name": "the-wandb-run"}}, "the-wandb-run"),
    ],
    ids=["run-name", "wandb-run-name"],
)
def test_the_model_and_its_config_are_saved_under_the_run_name(
    names, run_name, processed, tmp_path, monkeypatch
):
    """the top-level `run_name`, or without it the wandb block's"""
    cfg = base_training_cfg()
    del cfg["run_name"]
    cfg["wandb"] = {"project": "cotorra-tests"} | names.get("wandb", {})
    cfg |= {k: v for k, v in names.items() if k != "wandb"}
    trainer = trainer_with(cfg, processed, tmp_path)
    assert trainer.run_name == run_name
    monkeypatch.setattr(trainer.trainer, "train", lambda **kwargs: None)
    trainer.train()
    assert (tmp_path / "out" / f"mdl-{run_name}" / "config.json").is_file()
    assert (tmp_path / "out" / f"mdl-{run_name}-training.yaml").is_file()


def test_every_model_arg_lands_on_the_built_models_config(processed, tmp_path):
    """over what the named model's config says, beside the vocabulary size and
    special tokens the tokenizer gives"""
    args = TINY_MODEL_ARGS | {"num_hidden_layers": 2, "intermediate_size": 48}
    args |= {"rms_norm_eps": 1e-3}
    trainer = trainer_with(
        base_training_cfg(model={"model_args": args}), processed, tmp_path
    )
    model = trainer.model_init()
    for key, value in args.items():
        assert getattr(model.config, key) == value, key
    assert len(model.model.layers) == 2
    assert model.model.layers[0].mlp.up_proj.out_features == 48
    lookup = trainer.tkzr_cfg.lookup
    assert model.config.vocab_size == len(lookup)
    assert (model.config.bos_token_id, model.config.eos_token_id) == (
        lookup.BOS,
        lookup.EOS,
    )


PACKAGED_TRAINING_ARGS = default_cfg("cotorra", "training")["training_args"]


@pytest.fixture(scope="module")
def shipped_args_trainer(processed, tmp_path_factory) -> Trainer:
    """a trainer given the packaged `training_args` as they ship, `report_to:
    wandb` included, which only installs hf's callback until training starts"""
    cfg = base_training_cfg()
    cfg["training_args"] = dict(PACKAGED_TRAINING_ARGS)
    return trainer_with(cfg, processed, tmp_path_factory.mktemp("shipped-args"))


@pytest.mark.parametrize("key", list(PACKAGED_TRAINING_ARGS))
def test_every_packaged_training_arg_reaches_hfs_training_arguments(
    key, shipped_args_trainer
):
    """as it's written -- hf only wraps `report_to` in a list, and takes the
    strategies as enums that compare equal to their names -- rather than
    dropped along the way or overridden"""
    value = PACKAGED_TRAINING_ARGS[key]
    expected = [value] if key == "report_to" else value
    assert getattr(shipped_args_trainer.trainer.args, key) == expected


def test_the_batch_sizes_set_the_batches_training_and_evaluation_take(
    processed, tmp_path
):
    cfg = base_training_cfg(
        training_args={
            "per_device_train_batch_size": 3,
            "per_device_eval_batch_size": 5,
        }
    )
    hf = trainer_with(cfg, processed, tmp_path).trainer
    assert next(iter(hf.get_train_dataloader()))["input_ids"].shape == (3, 16)
    assert next(iter(hf.get_eval_dataloader()))["input_ids"].shape == (5, 16)


@pytest.mark.slow
def test_the_packaged_checkpointing_keeps_and_saves_the_best_model(
    processed, tmp_path, monkeypatch
):
    """
    the packaged scheme: evaluating and saving every tenth of the run, keeping
    the best checkpoint by `eval_loss`, lowest best -- by the end, it alone --
    and loading it then, which makes it the model saved as mdl-<run_name>. Its
    evaluations report losses scripted so that the best comes mid-run, which
    real ones at this scale wouldn't reliably do, and each checkpoint is
    copied aside as it's saved, to tell them apart afterwards
    """
    from safetensors.torch import load_file
    from transformers import TrainerCallback

    class CopiedAside(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            name = f"checkpoint-{state.global_step}"
            shutil.copytree(pathlib.Path(args.output_dir) / name, tmp_path / name)

    scheme = [
        "eval_strategy",
        "eval_steps",
        "save_strategy",
        "save_steps",
        "save_total_limit",
        "load_best_model_at_end",
        "metric_for_best_model",
        "greater_is_better",
        "prediction_loss_only",
    ]
    args = {key: PACKAGED_TRAINING_ARGS[key] for key in scheme} | {"max_steps": 10}
    trainer = trainer_with(base_training_cfg(training_args=args), processed, tmp_path)
    hf = trainer.trainer
    losses = iter([5.0, 4.0, 3.0, 2.0, 2.5, 3.5, 4.5, 4.0, 3.0, 2.2])
    evaluate, reported = hf.evaluate, []

    def scripted(*args, **kwargs):
        metrics = evaluate(*args, **kwargs)
        assert math.isfinite(metrics["eval_loss"])  # the real one, from the custom loss
        reported.append(metrics["eval_loss"])
        return metrics | {"eval_loss": next(losses)}

    monkeypatch.setattr(hf, "evaluate", scripted)
    hf.add_callback(CopiedAside())
    trainer.train()
    assert len(reported) == 10  # every tenth of the run
    assert hf.state.best_metric == 2.0
    assert pathlib.Path(hf.state.best_model_checkpoint).name == "checkpoint-4"
    assert [p.name for p in (tmp_path / "out").glob("checkpoint-*")] == ["checkpoint-4"]
    saved = load_file(tmp_path / "out" / "mdl-test-run" / "model.safetensors")
    best = load_file(tmp_path / "checkpoint-4" / "model.safetensors")
    last = load_file(tmp_path / "checkpoint-10" / "model.safetensors")
    assert set(saved) == set(best) == set(last)
    assert all(t.equal(saved[k], best[k]) for k in saved)
    assert not all(t.equal(saved[k], last[k]) for k in saved)


@pytest.mark.parametrize("loss_only", [True, False])
def test_prediction_loss_only_leaves_evaluation_its_loss_alone(
    loss_only, processed, tmp_path
):
    """the packaged `true` keeps evaluation from gathering every position's
    logits, which only the loss needs"""
    cfg = base_training_cfg(training_args={"prediction_loss_only": loss_only})
    hf = trainer_with(cfg, processed, tmp_path).trainer
    out = hf.predict(hf.eval_dataset)
    assert math.isfinite(out.metrics["test_loss"])
    if loss_only:
        assert out.predictions is None
    else:
        assert out.predictions.shape[:2] == (len(hf.eval_dataset), 16)


@pytest.fixture
def untrained(processed, tmp_path, monkeypatch) -> Trainer:
    """a trainer whose hf training is a no-op that records how it was called, so
    that `Trainer.train` goes straight on to saving"""
    trainer = trainer_with(base_training_cfg(), processed, tmp_path)
    trainer.calls = []
    monkeypatch.setattr(
        trainer.trainer, "train", lambda **kwargs: trainer.calls.append(kwargs)
    )
    return trainer


def test_training_verbosely_summarizes_the_trained_model(untrained, monkeypatch):
    """by sampling from it, starting at the tokenizer's BOS, and naming what it
    samples through the tokenizer's lookup turned around"""
    summaries = []
    monkeypatch.setattr(
        untrained.logger,
        "summarize_trained_model",
        lambda **kwargs: summaries.append(kwargs),
    )
    untrained.train()
    assert summaries == []
    untrained.train(verbose=True)
    [summary] = summaries
    lookup = untrained.tkzr_cfg.lookup
    assert summary["model"] is untrained.trainer.model
    assert summary["bos_token_id"] == lookup["BOS"]
    assert summary["reverse"] == {v: k for k, v in lookup.items()}


def test_resuming_asks_hf_for_the_latest_checkpoint_and_starts_afresh_failing_that(
    untrained, monkeypatch
):
    warned = []
    monkeypatch.setattr(untrained.logger, "warning", warned.append)
    untrained.train(resume_from_checkpoint=True)
    assert untrained.calls == [{"resume_from_checkpoint": True}]
    assert warned == []

    def train(**kwargs):
        untrained.calls.append(kwargs)
        if kwargs:
            raise ValueError("No valid checkpoint found in output directory")

    untrained.calls.clear()
    monkeypatch.setattr(untrained.trainer, "train", train)
    untrained.train(resume_from_checkpoint=True)
    assert untrained.calls == [{"resume_from_checkpoint": True}, {}]
    [warning] = warned
    assert "No valid checkpoint found" in warning
    untrained.calls.clear()
    untrained.train()
    assert untrained.calls == [{}]


def test_the_config_saved_beside_the_model_is_the_merged_one(
    processed, tmp_path, monkeypatch
):
    """the file, then the overrides, then the constructor's keyword arguments,
    as the run used them"""
    trainer = trainer_with(
        base_training_cfg(n_epochs=1),
        processed,
        tmp_path,
        overrides=["n_epochs=2", "~quantile_token_loss", "training_args.seed=7"],
        max_seq_len=8,
    )
    monkeypatch.setattr(trainer.trainer, "train", lambda **kwargs: None)
    trainer.train()
    saved = OmegaConf.load(tmp_path / "out" / "mdl-test-run-training.yaml")
    assert saved == trainer.cfg
    assert (saved.n_epochs, saved.max_seq_len, saved.training_args.seed) == (2, 8, 7)
    assert "quantile_token_loss" not in saved


# ------------------------------------------------ packing and per-record masking


def packed_cfg(**overrides) -> dict:
    """the shipped default, packed by best-fit decreasing and without time-based
    rope, which `doc_masking` can't take"""
    cfg = base_training_cfg(**({"packing": "bfd"} | overrides))
    del cfg["time_based_rope"]
    return cfg


@pytest.fixture(scope="module")
def masking_trainer(processed, tmp_path_factory) -> Trainer:
    home = tmp_path_factory.mktemp("doc-masking")
    return trainer_with(packed_cfg(doc_masking=True), processed, home)


def spans(eg: dict) -> list[tuple[int, int]]:
    """where each piece of a packed row starts and ends, its padding left out"""
    n = int((eg["pad_mask"] == 0).sum())
    starts = (eg["doc_pos"][:n] == 0).nonzero().flatten().tolist()
    return list(zip(starts, starts[1:] + [n]))


def busiest(dataset, n: int = 4) -> list[dict]:
    """the `n` packed rows holding the most pieces"""
    return sorted(dataset, key=lambda eg: -len(spans(eg)))[:n]


@pytest.mark.parametrize("how", ["true", "absent"])
def test_bfd_packing_needs_the_columns_hf_would_drop(how, processed, tmp_path):
    """hf drops every column the model's `forward` doesn't name unless told not
    to, its default; the padding would then lose its `pad_mask` and silently
    train as targets"""
    cfg = packed_cfg()
    if how == "true":
        cfg["training_args"]["remove_unused_columns"] = True
    else:
        del cfg["training_args"]["remove_unused_columns"]
    with pytest.raises(ValueError, match="remove_unused_columns: false"):
        trainer_with(cfg, processed, tmp_path)


def test_doc_masking_needs_bfd_packing(processed, tmp_path):
    with pytest.raises(ValueError, match="`doc_masking` needs `packing: bfd`$"):
        trainer_with(
            packed_cfg(packing="concat", doc_masking=True), processed, tmp_path
        )


def test_doc_masking_points_pad_at_the_rows_of_their_own_it_has(processed, tmp_path):
    with pytest.raises(ValueError, match="`packing: pad` keeps each record in a row"):
        trainer_with(packed_cfg(packing="pad", doc_masking=True), processed, tmp_path)


@pytest.mark.parametrize(
    "block, value",
    [("tnt_objective", {}), ("time_based_rope", {"sec_per_pos_id": 300})],
)
def test_doc_masking_refuses_what_it_does_not_yet_support(
    block, value, processed, tmp_path
):
    cfg = packed_cfg(doc_masking=True)
    cfg[block] = value
    with pytest.raises(ValueError, match="does not yet support"):
        trainer_with(cfg, processed, tmp_path)


def test_bfd_padding_is_no_target_for_the_lm_or_any_head(
    processed_with_end_times, tmp_path
):
    """the packer pads with zeros, which would train the time heads toward a gap
    of none (their losses keep any finite, non-negative target) and the
    disposition head toward its first class: nan for a time, -100 for a class or
    a token, which every loss skips. Nothing but the padding changes: a split
    record's chunk keeps the gap at its row's end, as concatenated rows do"""
    cfg = packed_cfg()
    cfg["tte_objective"] = {}
    cfg["tnt_objective"] = {"mixture_components": 3}
    cfg["disposition_objective"] = {}
    trainer = trainer_with(cfg, processed_with_end_times, tmp_path)
    dataset = trainer.trainer.train_dataset
    padded = sorted(dataset, key=lambda eg: -int(eg["pad_mask"].sum()))[:4]
    # a split record's chunk filling a row, its gap to the next token a real one
    split = [
        eg
        for eg in dataset
        if not eg["pad_mask"].any() and eg["hours_to_next_token"][-1].isfinite()
    ][:2]
    rows = padded + split
    batch = trainer.collate_fn(rows)
    pad = t.stack([eg["pad_mask"] for eg in rows]).bool()
    assert pad.any() and split

    assert (batch["labels"][pad] == -100).all()
    assert t.equal(batch["labels"][~pad], batch["input_ids"][~pad])
    for target in ("hours_to_end_time", "hours_to_next_token"):
        assert batch[target][pad].isnan().all()
        raw = t.stack([eg[target] for eg in rows])
        assert t.equal(batch[target][~pad].nan_to_num(-1.0), raw[~pad].nan_to_num(-1.0))
    assert (batch["disposition"][pad] == -100).all()
    raw = t.stack([eg["disposition"] for eg in rows])
    assert t.equal(batch["disposition"][~pad], raw[~pad])
    assert batch["hours_to_next_token"][len(padded) :, -1].isfinite().all()

    mdl = trainer.model_init()
    loss = trainer.trainer.compute_loss(mdl, batch)
    loss.backward()
    assert t.isfinite(loss)
    for head in mdl.heads.values():
        assert max(p.grad.abs().max().item() for p in head.parameters()) > 0

    # a mixture head conditions each position's gap on the token after it in
    # the row, and needs no mask for it: a piece ends short of its row only
    # where its record ends (a split record's other chunks each fill a row),
    # and a record's last token has no gap to score
    for eg in dataset:
        scored = eg["hours_to_next_token"][:-1].isfinite() & ~eg["pad_mask"][:-1].bool()
        assert t.equal(eg["doc_pos"][1:][scored], eg["doc_pos"][:-1][scored] + 1)


def test_doc_masking_builds_its_models_without_a_kv_cache(masking_trainer):
    """transformers reads restarting position ids as separate sequences only
    without one, and hf sets `training_args.use_cache` on the model it builds
    first, not on the one `model_init` rebuilds to train"""
    assert masking_trainer.model_init().config.use_cache is False


@pytest.mark.parametrize("attn", ["eager", None])
def test_attn_implementation_picks_the_models_attention(attn, processed, tmp_path):
    cfg = base_training_cfg(**({"attn_implementation": attn} if attn else {}))
    trainer = trainer_with(cfg, processed, tmp_path)
    assert trainer.model_init().config._attn_implementation == (attn or "sdpa")


def test_doc_masking_restarts_the_positions_and_skips_each_pieces_first_token(
    masking_trainer,
):
    rows = busiest(masking_trainer.trainer.train_dataset)
    batch = masking_trainer.collate_fn(rows)
    pos = t.stack([eg["doc_pos"] for eg in rows])
    pad = t.stack([eg["pad_mask"] for eg in rows]).bool()
    assert set(batch) == {"input_ids", "labels", "position_ids"}
    assert batch["input_ids"].shape == pos.shape  # a row each, as it was packed
    assert t.equal(batch["position_ids"], pos)
    unscored = (pos == 0) | pad
    assert (batch["labels"][unscored] == -100).all()
    assert t.equal(batch["labels"][~unscored], batch["input_ids"][~unscored])


def test_doc_masking_flattens_the_batch_for_flash_attention(
    masking_trainer, monkeypatch
):
    """whose varlen path takes only a batch of one row; sdpa and eager attention
    mask each row as it is. Read off the model, which `model.model_args` can
    build with flash attention as well as `attn_implementation` can"""
    rows = busiest(masking_trainer.trainer.train_dataset)
    per_row = masking_trainer.collate_fn(rows)
    config = masking_trainer.trainer.model.config
    monkeypatch.setattr(config, "_attn_implementation", "flash_attention_2")
    flat = masking_trainer.collate_fn(rows)
    assert set(flat) == set(per_row)
    for k, v in flat.items():
        assert t.equal(v, per_row[k].reshape(1, -1))


def test_doc_masking_keeps_each_packed_record_from_attending_to_the_others(
    masking_trainer,
):
    """every piece of a packed row gets the logits it gets alone; fed the row
    without the restarting position ids, the pieces after the first would see
    those before them"""
    mdl = masking_trainer.model_init().eval()
    rows = busiest(masking_trainer.trainer.train_dataset)
    batch = masking_trainer.collate_fn(rows)
    with t.no_grad():
        masked = mdl(input_ids=batch["input_ids"], position_ids=batch["position_ids"])
        unmasked = mdl(input_ids=batch["input_ids"])
    seen_across = False
    for r, eg in enumerate(rows):
        assert len(spans(eg)) > 1
        for start, end in spans(eg):
            with t.no_grad():
                alone = mdl(input_ids=eg["input_ids"][None, start:end]).logits[0]
            assert t.allclose(masked.logits[r, start:end], alone, atol=1e-5)
            seen_across |= not t.allclose(
                unmasked.logits[r, start:end], alone, atol=1e-5
            )
    assert seen_across


@pytest.mark.parametrize("wrap", [False, True], ids=["bare", "wrapped"])
def test_a_doc_masking_batch_is_refused_by_a_model_with_a_kv_cache(
    masking_trainer, wrap
):
    """asked of the model itself: under DDP or DataParallel, hf hands
    `compute_loss` the wrapper, which has no `config`"""
    mdl = masking_trainer.model_init()
    model = t.nn.DataParallel(mdl) if wrap else mdl
    batch = masking_trainer.collate_fn(busiest(masking_trainer.trainer.train_dataset))
    assert t.isfinite(masking_trainer.trainer.compute_loss(model, batch))
    mdl.config.use_cache = True
    with pytest.raises(AssertionError, match="use_cache=True"):
        masking_trainer.trainer.compute_loss(model, batch)


def test_doc_masking_refuses_to_flatten_for_data_parallel(
    processed, tmp_path, monkeypatch
):
    """which splits a batch by its rows across gpus, and a batch flattened for
    flash attention has one"""
    monkeypatch.setattr(TrainingArguments, "n_gpu", property(lambda self: 2))
    monkeypatch.setattr(
        "cotorra.trainer.is_flash_attention_requested", lambda **_: True
    )
    with pytest.raises(ValueError, match="DataParallel"):
        trainer_with(packed_cfg(doc_masking=True), processed, tmp_path)


def test_doc_masking_trains_and_evaluates_on_hfs_own_batches(masking_trainer):
    """hf's dataloaders, with the shipped `remove_unused_columns: false`, keep
    `doc_pos` for the collator, the tuning set's as well as the training set's"""
    trainer = masking_trainer.trainer
    for loader in (trainer.get_train_dataloader(), trainer.get_eval_dataloader()):
        assert set(next(iter(loader))) == {"input_ids", "labels", "position_ids"}
    mdl = masking_trainer.model_init()
    batch = masking_trainer.collate_fn(busiest(trainer.train_dataset))
    loss = trainer.compute_loss(mdl.train(), batch)
    loss.backward()
    assert t.isfinite(loss)
    assert math.isfinite(trainer.evaluate()["eval_loss"])


@pytest.mark.slow
def test_a_doc_masking_model_trains_and_saves(processed, tmp_path):
    trainer = trainer_with(packed_cfg(doc_masking=True), processed, tmp_path)
    trainer.train()
    saved = AutoModelForCausalLM.from_pretrained(tmp_path / "out" / "mdl-test-run")
    assert saved.config.vocab_size == len(trainer.tkzr_cfg.lookup)


def test_time_based_positions_attend_across_timestamps_with_or_without_a_cache(
    built_trainer,
):
    """gradient checkpointing turns the KV cache off, and given neither it nor a
    mask, transformers starts a new packed sequence wherever position ids don't
    step by exactly 1, as time-based ones don't at any gap between timestamps;
    the mask of ones `collate_fn` passes keeps attention whole"""
    mdl = built_trainer.model_init().eval()
    # rows whose tokens span more than one timestamp, so that there's a jump
    rows = [
        eg
        for eg in built_trainer.trainer.train_dataset
        if eg["s_elapsed"].unique().numel() > 2
    ][:2]
    batch = built_trainer.collate_fn(rows)
    del batch["labels"]
    with t.no_grad():
        cached = mdl(**batch, use_cache=True).logits
        uncached = mdl(**batch, use_cache=False).logits
        del batch["attention_mask"]
        split = mdl(**batch, use_cache=False).logits
    assert t.allclose(uncached, cached, atol=1e-5)
    assert not t.allclose(split, cached, atol=1e-3)


# ------------------------------------------ a record to a row, padded by the batch


@pytest.fixture(scope="module")
def pad_trainer(processed, tmp_path_factory) -> Trainer:
    """the shipped default, time-based rope and all, a record to a row"""
    home = tmp_path_factory.mktemp("pad")
    return trainer_with(base_training_cfg(packing="pad"), processed, home)


def mixed_lengths(dataset, n: int = 2) -> list[dict]:
    """`n` of the longest rows whose tokens span more than two timestamps, so
    that their time-based positions jump, beside the `n` shortest, so that a
    batch of them needs padding"""
    rows = sorted(dataset, key=lambda eg: len(eg["input_ids"]))
    jumpy = [eg for eg in rows[::-1] if eg["s_elapsed"].unique().numel() > 2]
    assert len(jumpy) >= n
    return jumpy[:n] + rows[:n]


def test_pad_pads_each_batch_on_the_right_to_its_longest_row(pad_trainer):
    """and only the padding goes unscored, beside each row's first token, which
    the lm never predicts; time-based positions, read off each row's own elapsed
    seconds, and a mask of ones, as for every packing"""
    rows = mixed_lengths(pad_trainer.trainer.train_dataset)
    batch = pad_trainer.collate_fn(rows)
    n = [len(eg["input_ids"]) for eg in rows]
    assert set(batch) == {"input_ids", "labels", "position_ids", "attention_mask"}
    assert batch["input_ids"].shape == (len(rows), max(n)) and min(n) < max(n)
    sec = pad_trainer.cfg.time_based_rope.sec_per_pos_id
    for r, eg in enumerate(rows):
        k = n[r]
        assert t.equal(batch["input_ids"][r, :k], eg["input_ids"])
        assert batch["labels"][r, 0] == -100
        assert t.equal(batch["labels"][r, 1:k], eg["input_ids"][1:])
        assert (batch["labels"][r, k:] == -100).all()
        expected = eg["s_elapsed"] / sec + t.arange(k)
        assert t.allclose(batch["position_ids"][r, :k], expected)
    assert t.equal(batch["attention_mask"], t.ones_like(batch["input_ids"]))


def test_pad_batches_count_only_the_targets_the_lm_scores(pad_trainer):
    """hf's own count of a batch's targets, `num_items_in_batch`, by which its
    loss divides, is each row's tokens but its first, on every transformers
    cotorra allows: 5.5.4 counts every label that isn't -100, so an unmasked
    first label would count one target a row too many, shrinking a short
    record's loss far more than a long one's"""
    rows = mixed_lengths(pad_trainer.trainer.train_dataset)
    batch = pad_trainer.collate_fn(rows)
    counted = pad_trainer.trainer._get_num_items_in_batch([batch], t.device("cpu"))
    assert int(counted) == sum(len(eg["input_ids"]) - 1 for eg in rows)


def test_a_padded_row_gets_the_logits_it_gets_alone(pad_trainer):
    """with a kv cache or without, as under gradient checkpointing: the padding
    comes after every token it could reach, which causal attention keeps from
    it, and the mask of ones keeps time-based positions from splitting a row
    where they jump. Alone, with a cache, nothing is split either way"""
    mdl = pad_trainer.model_init().eval()
    rows = mixed_lengths(pad_trainer.trainer.train_dataset)
    batch = pad_trainer.collate_fn(rows)
    del batch["labels"]
    sec = pad_trainer.cfg.time_based_rope.sec_per_pos_id
    with t.no_grad():
        for use_cache in (False, True):
            padded = mdl(**batch, use_cache=use_cache).logits
            for r, eg in enumerate(rows):
                k = len(eg["input_ids"])
                alone = mdl(
                    input_ids=eg["input_ids"][None],
                    position_ids=(eg["s_elapsed"] / sec + t.arange(k))[None],
                    use_cache=True,
                ).logits[0]
                assert t.allclose(padded[r, :k], alone, atol=1e-5)


def test_pad_padding_is_no_target_for_the_lm_or_any_head(
    processed_with_end_times, tmp_path
):
    """the collator pads with zeros, which would train the time heads toward a
    gap of none and the disposition head toward its first class: nan for a
    time, -100 for a class or a token, which every loss skips; a per-record
    head's weights are padded beside its targets"""
    cfg = base_training_cfg(packing="pad")
    cfg["tte_objective"] = {"per_record": True}
    cfg["tnt_objective"] = {"mixture_components": 3}
    cfg["disposition_objective"] = {"per_record": True}
    trainer = trainer_with(cfg, processed_with_end_times, tmp_path)
    dataset = trainer.trainer.train_dataset
    rows = mixed_lengths(dataset)
    batch = trainer.collate_fn(rows)
    n = t.tensor([len(eg["input_ids"]) for eg in rows])
    pad = t.arange(batch["input_ids"].shape[-1]) >= n[:, None]
    assert pad.any()

    assert (batch["labels"][pad] == -100).all()
    for target in ("hours_to_end_time", "hours_to_next_token", "disposition"):
        if batch[target].is_floating_point():
            assert batch[target][pad].isnan().all()
        else:
            assert (batch[target][pad] == -100).all()
        for r, eg in enumerate(rows):
            got, raw = batch[target][r, : n[r]], eg[target]
            assert t.equal(got.nan_to_num(-1.0), raw.nan_to_num(-1.0))
    for weights in ("hours_to_end_time_weight", "disposition_weight"):
        assert batch[weights].shape == batch["input_ids"].shape

    mdl = trainer.model_init()
    loss = trainer.trainer.compute_loss(mdl, batch)
    loss.backward()
    assert t.isfinite(loss)
    for head in mdl.heads.values():
        assert max(p.grad.abs().max().item() for p in head.parameters()) > 0

    # a mixture head conditions each position's gap on the token after it in
    # the row, the padding included, with no mask for it: a row ends short of
    # `max_seq_len` only where its record ends, whose last token has no gap to
    # score; one that a record continues past fills `max_seq_len`, which no
    # batch pads past
    ends = [eg["hours_to_next_token"][-1] for eg in dataset]
    lengths = row_lengths(dataset)
    assert all(e.isnan() for e, k in zip(ends, lengths) if k < trainer.cfg.max_seq_len)
    assert any(e.isfinite() for e in ends)


def drawn(sampler: TokenBudgetBatches, epoch: int | None = None) -> list[list[int]]:
    if epoch is not None:
        sampler.set_epoch(epoch)
    return list(sampler)


def test_token_budget_batches_are_drawn_by_their_seed_and_epoch():
    """alike in every trial of a search, whatever else drew from torch's own
    generator; redrawn by the epoch hf sets, so that a resumed run draws the
    batches it left off in, and as many as it says it holds"""
    lengths = [1 + (7 * i) % 16 for i in range(200)]
    sampler = TokenBudgetBatches(lengths, 64, seed=0)
    first = drawn(sampler)
    assert len(sampler) == len(first)
    assert sorted(i for batch in first for i in batch) == list(range(len(lengths)))
    t.manual_seed(123)
    assert drawn(TokenBudgetBatches(lengths, 64, seed=0)) == first
    assert drawn(TokenBudgetBatches(lengths, 64, seed=1)) != first
    assert drawn(sampler, epoch=1) != first
    assert drawn(sampler, epoch=0) == first
    assert drawn(TokenBudgetBatches(lengths, 64, seed=0), epoch=1) == drawn(
        sampler, epoch=1
    )
    # unseeded, the rows in their own order
    assert [i for b in drawn(TokenBudgetBatches(lengths, 64)) for i in b] == list(
        range(200)
    )


def test_pad_batches_by_a_budget_of_tokens_each_pass_apart(processed, tmp_path):
    """hf's own dataloaders, through `TokenBudgetBatches`: every row of every
    one of the loader's passes once, each batch holding as many rows as fit
    `per_device_train_batch_size` rows of `max_seq_len` once padded, so that
    batches of short rows hold more of them; seeded as hf seeds its samplers"""
    cfg = base_training_cfg(packing="pad", n_epochs=2)
    cfg["training_args"]["gradient_accumulation_steps"] = 2
    trainer = trainer_with(cfg, processed, tmp_path).trainer
    budget = trainer.args.per_device_train_batch_size * cfg["max_seq_len"]
    loader = trainer.get_train_dataloader()
    sampler = loader.batch_sampler
    assert type(sampler) is TokenBudgetBatches
    assert (sampler.budget, sampler.n_passes) == (budget, 2)
    assert sampler.seed == trainer.args.seed
    assert len(loader) == len(sampler)

    lengths = row_lengths(trainer.train_dataset)
    batches = drawn(sampler)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert all(len(b) * max(lengths[i] for i in b) <= budget for b in batches)
    assert max(map(len, batches)) > trainer.args.per_device_train_batch_size
    per_pass = len(lengths) // 2
    passes = [{i // per_pass for i in b} for b in batches]
    assert all(len(p) == 1 for p in passes)
    passes = [min(p) for p in passes]
    assert passes == sorted(passes) and set(passes) == {0, 1}

    widths = [b["input_ids"].shape for b in loader]
    assert len(widths) == len(batches)
    assert all(rows * width <= budget for rows, width in widths)


def test_tokens_per_batch_budgets_training_and_evaluation_alike(processed, tmp_path):
    """in place of the batch sizes' rows of `max_seq_len`, which otherwise set
    training's and evaluation's apart"""
    cfg = base_training_cfg(packing="pad")
    cfg["training_args"]["per_device_eval_batch_size"] = 3
    trainer = trainer_with(cfg, processed, tmp_path / "default").trainer
    n = cfg["max_seq_len"]
    assert (trainer.token_budget(True), trainer.token_budget(False)) == (2 * n, 3 * n)
    # read off the arguments as a search's trial leaves them
    trainer.args.per_device_train_batch_size = 4
    assert trainer.get_train_dataloader().batch_sampler.budget == 4 * n
    budgeted = trainer_with(cfg | {"tokens_per_batch": 5 * n}, processed, tmp_path)
    hf = budgeted.trainer
    assert (hf.token_budget(True), hf.token_budget(False)) == (5 * n, 5 * n)
    evaluated = hf.get_eval_dataloader().batch_sampler
    assert (evaluated.budget, evaluated.seed) == (5 * n, None)


def test_tokens_per_batch_has_to_hold_a_row(processed, tmp_path):
    cfg = base_training_cfg(packing="pad", tokens_per_batch=8)
    with pytest.raises(ValueError, match="can't hold a row of `max_seq_len: 16`"):
        trainer_with(cfg, processed, tmp_path)


def test_tokens_per_batch_needs_pad(processed, tmp_path):
    cfg = base_training_cfg(tokens_per_batch=64)
    with pytest.raises(ValueError, match="`tokens_per_batch` needs `packing: pad`"):
        trainer_with(cfg, processed, tmp_path)


@pytest.mark.parametrize("strategy", ["random", "sequential"])
def test_pad_refuses_a_sampling_strategy_it_would_ignore(strategy, processed, tmp_path):
    """drawn by a count of rows, at random or in turn, each of a short record's
    tokens would weigh far above a long one's; hf's `group_by_length` is what
    the budget does anyway"""
    cfg = base_training_cfg(packing="pad")
    cfg["training_args"]["train_sampling_strategy"] = strategy
    with pytest.raises(ValueError, match=f"train_sampling_strategy: {strategy}"):
        trainer_with(cfg, processed, tmp_path / strategy)
    cfg["training_args"]["train_sampling_strategy"] = "group_by_length"
    loader = trainer_with(cfg, processed, tmp_path).trainer.get_train_dataloader()
    assert type(loader.batch_sampler) is TokenBudgetBatches


def test_pad_refuses_to_train_across_processes(processed, tmp_path, monkeypatch):
    """before the datasets are built, as it needs only hf's arguments"""
    monkeypatch.setattr(TrainingArguments, "world_size", property(lambda self: 2))
    built = []
    monkeypatch.setattr(cotorra.trainer, "Loader", lambda *a: built.append(a))
    with pytest.raises(ValueError, match="doesn't yet train across processes"):
        trainer_with(base_training_cfg(packing="pad"), processed, tmp_path)
    assert built == []


# ------------------------------------------------------------ across processes


def test_the_datasets_are_built_by_one_process_while_the_others_wait(
    processed, tmp_path, monkeypatch
):
    """
    under `torchrun`, in hf's `main_process_first`: the first process builds
    the loader's split caches and the datasets, and the others read what it
    wrote, where they all wrote the caches at once, which left them unreadable.
    The first of all, or of each node if hf saves on each (`save_on_each_node`,
    for nodes that share no filesystem)
    """
    asked, inside = [], []
    first = TrainingArguments.main_process_first

    @contextlib.contextmanager
    def spy(self, local=True, desc="work"):
        asked.append(local)
        with first(self, local=local, desc=desc):
            inside.append(True)
            yield
            inside.append(False)

    def within(method):
        def wrapped(self, *args, **kwargs):
            assert inside and inside[-1], f"{method.__name__} outside it"
            return method(self, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(TrainingArguments, "main_process_first", spy)
    for name in ("__init__", "get_train_data", "get_tuning_data"):
        monkeypatch.setattr(Loader, name, within(getattr(Loader, name)))
    for each_node in (False, True):
        cfg = base_training_cfg()
        cfg["training_args"]["save_on_each_node"] = each_node
        trainer_with(cfg, processed, tmp_path / str(each_node))
    assert asked == [False, True]
    assert inside == [True, False] * 2


@pytest.mark.parametrize("saves", [True, False], ids=["saving", "other"])
def test_only_the_process_that_saves_writes_the_model_and_its_config(
    saves, processed, tmp_path, monkeypatch
):
    """each holds the same model, which every one used to save, and its config,
    over the others; now the one that saves hf's checkpoints does, and alone
    logs `--verbose`'s samples"""
    trainer = trainer_with(base_training_cfg(), processed, tmp_path)
    monkeypatch.setattr(trainer.trainer, "train", lambda **_: None)
    monkeypatch.setattr(TrainingArguments, "should_save", property(lambda _: saves))
    summaries = []
    monkeypatch.setattr(
        trainer.logger, "summarize_trained_model", lambda **kw: summaries.append(kw)
    )
    trainer.train(verbose=True)
    assert (tmp_path / "out" / "mdl-test-run").is_dir() == saves
    assert (tmp_path / "out" / "mdl-test-run-training.yaml").is_file() == saves
    assert len(summaries) == saves


def test_pad_holds_each_gpus_share_of_a_batch_to_its_budget(
    processed, tmp_path, monkeypatch
):
    """`nn.DataParallel` splits a batch's k rows ceil(k / n_gpu) to a gpu, so a
    budget of all the gpus' tokens together would let the one given the larger
    share of an uneven split run past its own; each gpu's is held to it"""
    monkeypatch.setattr(TrainingArguments, "n_gpu", property(lambda self: 2))
    trainer = trainer_with(base_training_cfg(packing="pad"), processed, tmp_path)
    hf = trainer.trainer
    budget = hf.args.per_device_train_batch_size * trainer.cfg.max_seq_len
    assert hf.token_budget(True) == budget
    sampler = hf.get_train_dataloader().batch_sampler
    assert (sampler.budget, sampler.shards) == (budget, 2)
    lengths = row_lengths(hf.train_dataset)
    batches = drawn(sampler)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert all(-(-len(b) // 2) * max(lengths[i] for i in b) <= budget for b in batches)
    # and still more than one gpu's worth to a batch
    assert any(len(b) * max(lengths[i] for i in b) > budget for b in batches)
    assert hf.get_eval_dataloader().batch_sampler.shards == 2


def test_pad_refuses_auto_find_batch_size(processed, tmp_path):
    """which halves the batch size hf hands a dataloader once memory runs out,
    where `pad`'s budget reads `tokens_per_batch` or the arguments' own batch
    size, so that every retry would rebuild the batches that ran out"""
    cfg = base_training_cfg(packing="pad")
    cfg["training_args"]["auto_find_batch_size"] = True
    with pytest.raises(ValueError, match="auto_find_batch_size` can't shrink"):
        trainer_with(cfg, processed, tmp_path)


def test_pad_refuses_time_based_rope_with_flash_attention(
    processed, tmp_path, monkeypatch
):
    """which reads a batch of one row's time-based position ids as several
    sequences, splitting attention wherever they jump, where `pad` puts a row
    over half its budget in a batch alone; without time-based rope, flash
    attention has no such ids to misread"""
    monkeypatch.setattr(
        "cotorra.trainer.is_flash_attention_requested", lambda **_: True
    )
    cfg = base_training_cfg(packing="pad")
    assert "time_based_rope" in cfg
    with pytest.raises(ValueError, match="does not support flash attention"):
        trainer_with(cfg, processed, tmp_path / "rope")
    del cfg["time_based_rope"]
    assert trainer_with(cfg, processed, tmp_path).trainer.pad_rows


def test_other_packings_leave_their_rows_to_hfs_samplers(built_trainer):
    trainer = built_trainer.trainer
    assert type(trainer._get_train_sampler()) is t.utils.data.RandomSampler
    loader = trainer.get_train_dataloader()
    assert type(loader.batch_sampler) is not TokenBudgetBatches


@pytest.mark.parametrize("custom_loss", [True, False])
def test_pad_eval_loss_is_a_mean_over_the_tokens_scored(
    custom_loss, processed, tmp_path
):
    """its batches hold rows by the dozen or a few at a time, and hf's own
    `eval_loss`, weighing each batch's mean by its rows, would weigh each of a
    short record's tokens far above a long one's: each row's mean loss, scored
    alone, weighted by its targets. The quantile-token term averages over its
    own positions, so its evaluation denominator must differ from the LM's"""
    cfg = base_training_cfg(packing="pad", custom_loss=custom_loss)
    trainer = trainer_with(cfg, processed, tmp_path)
    hf = trainer.trainer
    widths = [b["input_ids"].shape for b in hf.get_eval_dataloader()]
    assert len({rows for rows, _ in widths}) > 1
    mdl = hf.model.eval()
    sums = collections.defaultdict(float)
    denominators, n = collections.defaultdict(int), 0
    with t.no_grad():
        for eg in hf.eval_dataset:
            batch = {k: v.to(mdl.device) for k, v in trainer.collate_fn([eg]).items()}
            labels = batch["labels"]
            scored = labels[:, 1:] != -100
            k = scored.sum().item()
            labels = batch.pop("labels")
            if custom_loss:
                terms = dict()
                trainer.loss(mdl(**batch), labels, terms)
                for name, term in terms.items():
                    if name == "quantile_token_loss":
                        categories = trainer.loss.__self__.label_to_cat.to(
                            labels.device
                        )[labels[:, 1:].clamp(min=0)]
                        count = (scored & (categories >= 0)).sum().item()
                    else:
                        count = k
                    sums[name] += count * term.item()
                    denominators[name] += count
            else:
                sums["loss"] += k * mdl(**batch, labels=labels).loss.item()
            n += k
    metrics = hf.evaluate()
    if custom_loss:
        expected = 0.0
        for name, total in sums.items():
            mean = total / denominators[name]
            assert metrics[f"eval_{name}"] == pytest.approx(mean, rel=1e-5)
            if name == "x_ent_loss":
                expected += mean
            elif name == "balanced_toi_loss":
                expected += cfg["balanced_toi_loss"]["bce_weight"] * mean
            elif name == "quantile_token_loss":
                expected += cfg["quantile_token_loss"]["qt_weight"] * mean
        assert denominators["quantile_token_loss"] != denominators["x_ent_loss"]
        assert metrics["eval_loss"] == pytest.approx(expected, rel=1e-5)
    else:
        assert metrics["eval_loss"] == pytest.approx(sums["loss"] / n, rel=1e-5)


def test_pad_eval_head_loss_uses_its_valid_targets(processed_with_end_times, tmp_path):
    cfg = base_training_cfg(packing="pad", tte_objective={})
    trainer = trainer_with(cfg, processed_with_end_times, tmp_path)
    hf = trainer.trainer
    mdl = hf.model.eval()
    total, denominator = 0.0, 0
    with t.no_grad():
        for eg in hf.eval_dataset:
            batch = {k: v.to(mdl.device) for k, v in trainer.collate_fn([eg]).items()}
            target = batch["hours_to_end_time"]
            valid = t.isfinite(target)
            labels = batch.pop("labels")
            terms = {}
            trainer.loss(mdl(**batch), labels, terms)
            term = terms["tte_loss"]
            count = valid.sum().item()
            total += count * term.item()
            denominator += count

    metrics = hf.evaluate()
    assert metrics["eval_tte_loss"] == pytest.approx(total / denominator, rel=1e-5)


def test_pad_eval_mixture_head_loss_leaves_each_rows_last_position_out(
    processed, tmp_path
):
    """which has no next token in its row to condition on: averaged over the
    positions the head scores (`Head.scored`), so that a row cut from a longer
    record, ending on a gap to its next chunk, counts no position the head
    leaves out"""
    cfg = base_training_cfg(packing="pad", tnt_objective={"mixture_components": 3})
    trainer = trainer_with(cfg, processed, tmp_path)
    hf = trainer.trainer
    mdl = hf.model.eval()
    head = mdl.heads["tnt"]
    total, n, cut = 0.0, 0, 0
    with t.no_grad():
        for eg in hf.eval_dataset:
            batch = {k: v.to(mdl.device) for k, v in trainer.collate_fn([eg]).items()}
            labels = batch.pop("labels")
            terms = dict()
            trainer.loss(mdl(**batch), labels, terms)
            k = head.scored(batch["hours_to_next_token"]).sum().item()
            total += k * terms["tnt_loss"].item()
            n += k
            cut += bool(batch["hours_to_next_token"][0, -1].isfinite())
    assert cut
    assert hf.evaluate()["eval_tnt_loss"] == pytest.approx(total / n, rel=1e-5)


def test_other_packings_evaluate_as_hf_does(processed_with_end_times, tmp_path):
    """`packing: pad` aside, `eval_loss` is hf's own, each batch's loss weighted
    by its rows, and so is each logged term, as released: a run picks the
    checkpoint it always did, though a head scores a batch's tokens unevenly"""
    cfg = base_training_cfg(tte_objective={}, disposition_objective={})
    trainer = trainer_with(cfg, processed_with_end_times, tmp_path)
    hf = trainer.trainer
    mdl = hf.model.eval()
    sums, rows = collections.defaultdict(float), 0
    with t.no_grad():
        for batch in hf.get_eval_dataloader():
            batch = dict(batch)
            labels = batch.pop("labels")
            terms, k = dict(), len(labels)
            sums["loss"] += k * trainer.loss(mdl(**batch), labels, terms).item()
            for name, term in terms.items():
                sums[name] += k * term.item()
            rows += k
    assert {"tte_loss", "disposition_loss"} < set(sums)
    metrics = hf.evaluate()
    for name, total in sums.items():
        assert metrics[f"eval_{name}"] == pytest.approx(total / rows, rel=1e-5)


def test_pad_eval_loss_of_another_loss_function_is_a_mean_over_the_tokens(
    pad_trainer, monkeypatch
):
    """one that counts nothing of its own, as `Loss` does: each batch's loss
    weighted by the tokens its lm scores"""
    hf = pad_trainer.trainer
    mdl = hf.model.eval()

    def loss_func(outputs, labels, terms):
        return outputs.logits.float().square().mean()

    monkeypatch.setattr(hf, "compute_loss_func", loss_func)
    total, n = 0.0, 0
    with t.no_grad():
        for batch in hf.get_eval_dataloader():
            batch = dict(batch)
            k = (batch.pop("labels")[:, 1:] != -100).sum().item()
            total += k * loss_func(mdl(**batch), None, dict()).item()
            n += k
    assert hf.evaluate()["eval_loss"] == pytest.approx(total / n, rel=1e-5)


def test_pad_trains_and_evaluates_on_hfs_own_batches(pad_trainer):
    """hf's dataloaders, through the batch samplers and the collator:
    training's batch holding the longest row first, evaluation's batches
    longest first"""
    trainer = pad_trainer.trainer
    first = next(iter(trainer.get_train_dataloader()))
    assert set(first) == {"input_ids", "labels", "position_ids", "attention_mask"}
    assert first["input_ids"].shape[-1] == max(row_lengths(trainer.train_dataset))
    widths = [b["input_ids"].shape[-1] for b in trainer.get_eval_dataloader()]
    assert widths == sorted(widths, reverse=True) and len(set(widths)) > 1
    # on the device accelerate moved the batch to
    mdl = pad_trainer.model_init().to(first["input_ids"].device)
    loss = trainer.compute_loss(mdl.train(), first)
    loss.backward()
    assert t.isfinite(loss)
    assert math.isfinite(trainer.evaluate()["eval_loss"])


def test_pad_keeps_its_eval_dataloader_with_persistent_workers(
    pad_trainer, processed, tmp_path
):
    """as hf keeps its own, so that later evaluations reuse its workers rather
    than start them anew; without persistent workers, it keeps none. Built but
    never iterated, so no worker starts"""
    cfg = base_training_cfg(packing="pad")
    cfg["training_args"] |= {
        "dataloader_num_workers": 1,
        "dataloader_persistent_workers": True,
    }
    hf = trainer_with(cfg, processed, tmp_path).trainer
    loader = hf.get_eval_dataloader()
    assert type(loader.batch_sampler) is TokenBudgetBatches
    assert hf._eval_dataloaders["eval"] is loader
    pad_trainer.trainer.get_eval_dataloader()
    assert "eval" not in getattr(pad_trainer.trainer, "_eval_dataloaders", {})


def test_pad_gives_hfs_own_loss_a_target_in_every_batch(processed, tmp_path):
    """which averages each batch's loss over its targets: a batch of rows of one
    token, none of which has a next token to predict, would score a nan, and
    under `eval_loss` or a step's gradient, spoil every other"""
    trainer = trainer_with(
        base_training_cfg(packing="pad", custom_loss=False), processed, tmp_path
    )
    for dataset in (trainer.trainer.train_dataset, trainer.trainer.eval_dataset):
        assert min(row_lengths(dataset)) > 1
    one_token = trainer.collate_fn(
        [{"input_ids": t.tensor([3]), "s_elapsed": t.tensor([0.0])}] * 2
    )
    with t.no_grad():
        assert trainer.model_init()(**one_token).loss.isnan()
    assert math.isfinite(trainer.trainer.evaluate()["eval_loss"])


@pytest.mark.slow
def test_a_pad_model_with_heads_trains_evaluates_and_saves(
    processed_with_end_times, tmp_path
):
    cfg = base_training_cfg(packing="pad", tnt_objective={"mixture_components": 3})
    cfg["training_args"] |= {"eval_strategy": "steps", "eval_steps": 2}
    trainer = trainer_with(cfg, processed_with_end_times, tmp_path)
    trainer.train()
    saved = AutoModelForCausalLM.from_pretrained(tmp_path / "out" / "mdl-test-run")
    assert list(saved.heads) == ["tnt"]
    assert saved.config.text_config.vocab_size == len(trainer.tkzr_cfg.lookup)


# ------------------------------------------------------------- label smoothing


def smoothed_cfg(**overrides) -> dict:
    cfg = base_training_cfg(**overrides)
    cfg["training_args"]["label_smoothing_factor"] = 0.1
    return cfg


def test_label_smoothing_is_refused_for_heads_on_hfs_own_loss(processed, tmp_path):
    """hf pops the labels to smooth its loss itself, so the model, given none,
    adds no head's term; and cotorra's class isn't among the causal lms whose
    labels hf shifts, so each token would be scored against itself"""
    with pytest.raises(ValueError, match="label_smoothing_factor"):
        trainer_with(
            smoothed_cfg(custom_loss=False, tnt_objective={}), processed, tmp_path
        )


def test_label_smoothing_is_flagged_as_doing_nothing_with_a_custom_loss(
    processed, tmp_path
):
    """which replaces the loss hf smooths; it still trains, as it did, unsmoothed"""
    with pytest.warns(UserWarning, match="no effect with `custom_loss: true`"):
        trainer = trainer_with(smoothed_cfg(), processed, tmp_path)
    assert trainer.loss is not None


def test_label_smoothing_is_left_to_hf_for_a_model_without_heads(processed, tmp_path):
    """on hf's own loss, which smooths it, shifting the labels, as it should"""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer = trainer_with(smoothed_cfg(custom_loss=False), processed, tmp_path)
    assert not [w for w in caught if "label_smoothing_factor" in str(w.message)]
    assert trainer.trainer.label_smoother is not None
