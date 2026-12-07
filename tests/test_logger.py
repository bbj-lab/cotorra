#!/usr/bin/env python3

"""tests for cotorra.logger.Logger"""

import logging

import polars as pl
import pytest
from rich.logging import RichHandler

from cotorra.logger import Logger


class _Capture(logging.Handler):
    """collects formatted records; `Logger` instances aren't fetched via
    `logging.getLogger()` and set `propagate = False`, so pytest's `caplog`
    (which attaches to the registry/root logger) can't see their records --
    attach this directly to the instance under test instead"""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def logger():
    return Logger()


@pytest.fixture
def capture(logger):
    cap = _Capture()
    logger.addHandler(cap)
    return cap


def test_logger_is_configured_for_info_level_rich_output(logger):
    assert logger.level == logging.INFO
    assert logger.propagate is False
    assert len(logger.handlers) == 1
    assert isinstance(logger.handlers[0], RichHandler)


def test_info_and_warning_do_not_raise(logger):
    logger.info("hello")
    logger.warning("uh oh")


def test_summarize_trained_model_generates_samples(built_trainer, logger, capture):
    tkzr_cfg = built_trainer.tkzr_cfg
    reverse = {v: k for k, v in tkzr_cfg.lookup.items()}

    logger.summarize_trained_model(
        built_trainer.model,
        bos_token_id=tkzr_cfg.lookup["BOS"],
        reverse=reverse,
        n_samp=1,
        max_len=8,
    )
    assert any("Sample 1" in m for m in capture.messages)


@pytest.fixture
def preds_df():
    n = 20
    future = [i % 2 == 0 for i in range(n)]
    score = [0.9 if f else 0.1 for f in future]
    return pl.LazyFrame(
        {
            "foo//bar_past": [False] * n,
            "foo//bar_future": future,
            "foo//bar_rep_score": score,
        }
    )


def test_summarize_preds_handles_a_single_method_column(preds_df, logger, capture):
    logger.summarize_preds(preds_df, ["foo//bar"])
    assert any("method='rep'" in m for m in capture.messages)


def test_summarize_preds_warns_on_non_finite_scores(logger, capture):
    n = 20
    future = [i % 2 == 0 for i in range(n)]
    score = [
        float("nan") if i == 0 else (0.9 if f else 0.1) for i, f in enumerate(future)
    ]
    df = pl.LazyFrame(
        {
            "foo//bar_past": [False] * n,
            "foo//bar_future": future,
            "foo//bar_rep_score": score,
        }
    )
    logger.summarize_preds(df, ["foo//bar"])
    assert any("non-finite" in m for m in capture.messages)


@pytest.fixture
def fast_bootstrap(monkeypatch) -> list[dict]:
    """`summarize_preds`'s bootstrap cut to a few resamples, recording how it's
    asked for each interval"""
    import cotorra.logger
    from cotorra.util import bootstrap_ci

    asked = []

    def bootstrap(y_true, y_score, **kwargs):
        asked.append(kwargs)
        return bootstrap_ci(y_true, y_score, **kwargs | {"n_samples": 20})

    monkeypatch.setattr(cotorra.logger, "bootstrap_ci", bootstrap)
    return asked


def test_summarize_preds_stratifies_the_bootstrap_for_a_rare_outcome(
    logger, capture, fast_bootstrap
):
    """under one positive in a thousand, a resample could easily hold none, so
    each class is resampled on its own; the intervals still get logged"""
    n = 2_000
    future = [i == 7 for i in range(n)]
    df = pl.LazyFrame(
        {
            "foo//bar_past": [False] * n,
            "foo//bar_future": future,
            "foo//bar_rep_score": [0.9 if f else 0.1 for f in future],
        }
    )
    logger.summarize_preds(df, ["foo//bar"])
    assert "using stratified sampling due to rarity" in capture.messages
    assert [kwargs["stratified"] for kwargs in fast_bootstrap] == [True]
    assert any(m.startswith("roc_auc") for m in capture.messages)


def test_summarize_preds_summarizes_each_method_it_has_scores_for(
    preds_df, logger, capture, fast_bootstrap
):
    """in the order mc, scope, reach, rep, each method a `<token>_<method>_score`
    column holds; a common outcome resampled as a whole"""
    df = preds_df.with_columns(
        pl.col("foo//bar_rep_score").alias(f"foo//bar_{method}_score")
        for method in ("mc", "reach")
    )
    logger.summarize_preds(df, ["foo//bar"])
    methods = [m for m in capture.messages if m.startswith("method=")]
    assert methods == ["method='mc'", "method='reach'", "method='rep'"]
    assert [kwargs["stratified"] for kwargs in fast_bootstrap] == [False] * 3
    assert "using stratified sampling due to rarity" not in capture.messages


def test_summarize_preds_summarizes_the_methods_it_is_told_of(
    preds_df, logger, capture, fast_bootstrap
):
    """a scorer whose columns are named for a method of its own (a baseline's
    featurization) names it, and only those columns are summarized, for each
    token in turn"""
    df = preds_df.with_columns(
        pl.col(f"foo//bar_{name}").alias(f"foo//baz_{name}")
        for name in ("past", "future", "rep_score")
    ).with_columns(
        pl.col(f"foo//{tt}_rep_score").alias(f"foo//{tt}_counts_score")
        for tt in ("bar", "baz")
    )
    logger.summarize_preds(
        df, ["foo//bar", "foo//baz"], methods=(m for m in ["counts"])
    )
    methods = [m for m in capture.messages if m.startswith("method=")]
    assert methods == ["method='counts'"] * 2
    assert len(fast_bootstrap) == 2


def test_summarize_preds_passes_over_a_token_without_labels(
    preds_df, logger, capture, fast_bootstrap
):
    """
    which generative scoring scores all the same, unable to tell whose past
    holds it; its summary raised polars' `ColumnNotFoundError`, after the scores
    were written, and the tokens after it went unsummarized
    """
    df = preds_df.with_columns(pl.col("foo//bar_rep_score").alias("foo//baz_rep_score"))
    logger.summarize_preds(df, ["foo//baz", "foo//bar"])
    assert "No `foo//baz_past` and `foo//baz_future` labels to summarize." in (
        capture.messages
    )
    assert len(fast_bootstrap) == 1  # foo//bar's
    assert any(m.startswith("roc_auc") for m in capture.messages)


def test_summarize_preds_passes_over_scores_none_of_which_is_finite(
    preds_df, logger, capture, fast_bootstrap
):
    """as a scorer writes for an outcome it could fit nothing to, whose
    intervals would otherwise be a constant's, the nans read as zeros"""
    df = preds_df.with_columns(pl.lit(float("nan")).alias("foo//bar_rep_score"))
    logger.summarize_preds(df, ["foo//bar"])
    assert "No finite rep estimates for foo//bar." in capture.messages
    assert fast_bootstrap == []
