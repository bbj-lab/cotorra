#!/usr/bin/env python3

"""tests for cotorra.boosters"""

import numpy as np
import pytest
from helpers import LIBOMP_HINT

from cotorra import boosters

# Holzmüller, Grinsztajn and Steinwart (2024), pytabkit's `LGBM_TD_CLASS` and
# `XGB_TD_CLASS`, in each library's sklearn names
TD = {
    "lightGBM": dict(
        n_estimators=1000,
        learning_rate=0.04,
        num_leaves=50,
        min_child_samples=40,
        min_child_weight=1e-7,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=1.0,
        max_bin=255,
    ),
    "XGBoost": dict(
        n_estimators=1000,
        learning_rate=0.08,
        max_depth=6,
        min_child_weight=5e-6,
        reg_lambda=0.0,
        subsample=0.65,
        colsample_bylevel=0.9,
        tree_method="hist",
        max_bin=256,
    ),
}
BUILD = {"lightGBM": boosters.lightgbm, "XGBoost": boosters.xgboost}


@pytest.mark.parametrize("name", list(TD))
def test_boosters_ship_the_pretuned_defaults(name):
    params = BUILD[name]().get_params()
    assert {k: params[k] for k in TD[name]} == TD[name]


def noisy_rare_outcome(seed: int = 0):
    """a rare outcome (2%) that one feature of 20 shifts, as the scorers meet:
    a fixed number of rounds would fit the noise"""
    rng = np.random.default_rng(seed)
    n = 6000
    X = rng.normal(size=(n, 20)).astype(np.float32)
    y = (rng.random(n) < 1 / (1 + np.exp(-(X[:, 0] - 4.5)))).astype(int)
    return X[:4000], y[:4000], X[4000:5000], y[4000:5000], X[5000:], y[5000:]


@pytest.mark.parametrize("name", list(TD))
def test_boosters_stop_early_on_the_tuning_split_and_predict_from_the_best_round(
    name, boosters_usable
):
    if not boosters_usable[name]:
        pytest.skip(LIBOMP_HINT)
    X, y, eval_X, eval_y, test_X, _ = noisy_rare_outcome()
    mdl = BUILD[name]()
    mdl.fit(X, y, **boosters.fit_kwargs(mdl, eval_X, eval_y))
    best = mdl.best_iteration_ if name == "lightGBM" else mdl.best_iteration
    # stopped well short of the 1000 rounds allowed, the patience past its best
    assert best < 1000 - boosters.EARLY_STOPPING_ROUNDS
    # and it predicts from that best round, not the last one fit
    if name == "lightGBM":
        at_best = mdl.predict_proba(test_X, num_iteration=best)
    else:
        at_best = mdl.predict_proba(test_X, iteration_range=(0, best + 1))
    np.testing.assert_allclose(mdl.predict_proba(test_X), at_best)


@pytest.mark.parametrize("name", list(TD))
def test_boosters_fit_every_round_without_a_tuning_split(name, boosters_usable):
    """as the scorers fit them when no tuning row is scored: XGBoost, built to
    stop early, refused to fit without one"""
    if not boosters_usable[name]:
        pytest.skip(LIBOMP_HINT)
    X, y, *_ = noisy_rare_outcome()
    mdl = BUILD[name]().set_params(n_estimators=20)
    mdl.fit(X, y)
    rounds = (
        mdl.booster_.current_iteration()
        if name == "lightGBM"
        else mdl.get_booster().num_boosted_rounds()
    )
    assert rounds == 20
