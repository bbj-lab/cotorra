#!/usr/bin/env python3

"""
the gradient-boosted trees the scorers fit, with general-purpose defaults
"""

import typing

import lightgbm as lgb
import numpy as np
import xgboost as xgb

# rounds without improvement in the tuning split's log loss before a booster
# stops, keeping its best round
EARLY_STOPPING_ROUNDS = 300


def lightgbm() -> lgb.LGBMClassifier:
    """
    lightGBM with the classification defaults that Holzmüller, Grinsztajn and
    Steinwart (NeurIPS 2024, "Better by default", `LGBM_TD_CLASS` in pytabkit)
    tuned across one benchmark of datasets and checked on another: up to 1000
    rounds at a learning rate of 0.04, stopped early on the tuning split (see
    `fit_kwargs`)
    """
    return lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.04,
        num_leaves=50,
        min_child_samples=40,  # min_data_in_leaf
        min_child_weight=1e-7,  # min_sum_hessian_in_leaf
        subsample=0.75,  # bagging_fraction
        subsample_freq=1,  # bagging_freq
        colsample_bytree=1.0,  # feature_fraction
        max_bin=255,
        n_jobs=-1,
        verbose=-1,
    )


def xgboost() -> xgb.XGBClassifier:
    """XGBoost with the same paper's classification defaults (`XGB_TD_CLASS`),
    stopped early, as lightGBM is, only once `fit_kwargs` hands it the tuning
    split"""
    return xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.08,
        max_depth=6,
        min_child_weight=5e-6,
        reg_lambda=0.0,
        subsample=0.65,
        colsample_bylevel=0.9,
        tree_method="hist",
        max_bin=256,
        eval_metric="logloss",
        n_jobs=-1,
    )


def fit_kwargs(
    mdl: lgb.LGBMClassifier | xgb.XGBClassifier, eval_X: typing.Any, eval_y: np.ndarray
) -> dict[str, typing.Any]:
    """
    what `mdl.fit` takes to stop early on the tuning split's `eval_X` and
    `eval_y` (lightgbm 4.7 deprecates `eval_set` for `eval_X` and `eval_y`, which
    xgboost's `fit` doesn't take); each predicts from its best round after.
    XGBoost's `fit` takes no patience either, so it's set on `mdl` here: set
    from the start, it would refuse to fit without a tuning split
    """
    if isinstance(mdl, lgb.LGBMClassifier):
        return dict(
            eval_X=eval_X,
            eval_y=eval_y,
            eval_metric="binary_logloss",
            callbacks=[
                lgb.early_stopping(
                    EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False
                )
            ],
        )
    mdl.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    return dict(eval_set=[(eval_X, eval_y)], verbose=False)
