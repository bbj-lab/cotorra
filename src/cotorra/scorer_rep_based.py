#!/usr/bin/env python3

"""
make representation-based predictions on held-out data
"""

import enum
import fnmatch
import pathlib
import typing

import numpy as np
import polars as pl
import sklearn as skl
import tqdm

from cotorra import boosters
from cotorra.configurable import Configurable, load_yaml
from cotorra.util import labeled_outcomes, unfittable

# the estimators `score_label` hands the tuning split to stop early on
# (`boosters.fit_kwargs`), when any of its rows is scored: lightgbm refuses an
# empty one, and without one both fit every round
EVAL_SET_ESTIMATORS = ("lightgbm", "xgboost")


class EstimatorType(str, enum.Enum):
    knn = "k-NN"
    lightgbm = "lightGBM"
    logistic = "logistic"
    logistic_z = "logistic-z"
    logistic_cv = "logistic-CV"
    logistic_cv_z = "logistic-CV-z"
    xgboost = "XGBoost"


class RepBasedScorer(Configurable):
    default_file = "scoring.yaml"

    def __init__(
        self,
        scoring_cfg: pathlib.Path | str | None = None,
        processed_data_home: pathlib.Path | str | None = None,
        model_home: pathlib.Path | str | None = None,
        output_home: pathlib.Path | str | None = None,
        training_home: pathlib.Path | str | None = None,
        estimator_type: EstimatorType
        | typing.Literal[
            "k-NN",
            "lightGBM",
            "logistic",
            "logistic-z",
            "logistic-CV",
            "logistic-CV-z",
            "XGBoost",
        ] = "lightGBM",
        **kwargs,
    ) -> None:
        self.require(processed_data_home=processed_data_home, model_home=model_home)
        super().__init__(scoring_cfg, **kwargs)
        self.processed_data_home, self.model_home = map(
            lambda x: pathlib.Path(x).expanduser().resolve(),
            (processed_data_home, model_home),
        )
        self.training_home = (
            pathlib.Path(training_home).expanduser().resolve()
            if training_home is not None
            else self.processed_data_home
        )
        self.output_home = (
            pathlib.Path(output_home).expanduser().resolve()
            if output_home is not None
            else self.processed_data_home
        ) / f"scores-rep-based-{self.model_home.name}.parquet"
        self.tkzr_cfg = load_yaml(self.processed_data_home / "tokenizer.yaml")

        self.splits = ("train", "tuning", "held_out")
        # a member or its value alike: `score_label` matches on the value, which
        # `str` doesn't give a `(str, enum.Enum)` member
        self.estimator_type = (
            estimator_type.value
            if isinstance(estimator_type, EstimatorType)
            else estimator_type
        )

        # each split's features, in shards if extract cut them: the held-out
        # split's from `processed_data_home`, the others' from `training_home`
        globs = {
            s: (self.processed_data_home if s == "held_out" else self.training_home)
            / f"features-{s}*-{self.model_home.name}.parquet"
            for s in self.splits
        }
        # looked for first, as polars, given a pattern that matches nothing,
        # raises a ComputeError of its own, which doesn't say to extract them
        missing = [str(g) for g in globs.values() if not any(g.parent.glob(g.name))]
        if missing:
            raise FileNotFoundError(
                f"found no features matching {', '.join(missing)}; run "
                "`cotorra extract` first"
            )
        self.features = {
            s: np.vstack(
                pl.scan_parquet(g).select("features").collect().to_series().to_list()
            )
            for s, g in globs.items()
        }

        self.labels = {
            s: pl.scan_parquet(
                (self.processed_data_home if s == "held_out" else self.training_home)
                / f"{s}_for_inference.parquet"
            )
            for s in self.splits
        }

        self.grokked_outcome_tokens = labeled_outcomes(
            [
                x
                for x in self.tkzr_cfg.lookup.keys()
                if any(fnmatch.fnmatch(x, p) for p in self.cfg.score.target_tokens)
            ],
            self.labels.values(),
            self.logger,
        )
        self.logger.info(
            f"Processed expressions to generate {self.grokked_outcome_tokens=}"
        )

    def score_label(self, target_token: str = "DSCG//expired") -> np.ndarray:
        cols = (~pl.col(f"{target_token}_past"), f"{target_token}_future")
        train_valid, train_label = (
            self.labels["train"].select(*cols).collect().to_numpy().T
        )
        tuning_valid, tuning_label = (
            self.labels["tuning"].select(*cols).collect().to_numpy().T
        )
        held_out_valid = (
            self.labels["held_out"].select(cols[0]).collect().to_numpy().ravel()
        )
        if (why := unfittable(train_label[train_valid])) is not None:
            self.logger.warning(f"Scoring {target_token} nan, fitting nothing: {why}")
            return np.full(held_out_valid.shape, np.nan)
        # an estimator refuses to predict for no rows (XGBoost's probabilities
        # for none have no second column), which ended the run
        if not held_out_valid.any():
            self.logger.warning(
                f"Scoring {target_token} nan, fitting nothing: no held-out row's "
                "past lacks it"
            )
            return np.full(held_out_valid.shape, np.nan)

        match str(self.estimator_type).lower():
            case "logistic" | "lr" | "logistic-regression":
                self.logger.info("Using logistic regression classifier")
                mdl = skl.linear_model.LogisticRegression(max_iter=10_000)
            case "logistic-z" | "lr-z" | "logistic-regression-z":
                self.logger.info(
                    "Using logistic regression classifier on z-scored features"
                )
                mdl = skl.pipeline.make_pipeline(
                    skl.preprocessing.StandardScaler(),
                    skl.linear_model.LogisticRegression(max_iter=10_000),
                )
            case "logistic-cv" | "lr-cv":
                self.logger.info(
                    "Using logistic regression classifier with cross-validation"
                )
                mdl = skl.linear_model.LogisticRegressionCV(
                    n_jobs=-1,
                    scoring="roc_auc",
                    max_iter=10_000,
                    use_legacy_attributes=False,
                    l1_ratios=(0,),
                )
            case "logistic-cv-z" | "lr-cv-z":
                self.logger.info(
                    "Using logistic regression classifier with cross-validation "
                    "on z-scored features"
                )
                mdl = skl.pipeline.make_pipeline(
                    skl.preprocessing.StandardScaler(),
                    skl.linear_model.LogisticRegressionCV(
                        n_jobs=-1,
                        scoring="roc_auc",
                        max_iter=10_000,
                        use_legacy_attributes=False,
                        l1_ratios=(0,),  # suppresses a warning
                    ),
                )
            case "k-nn" | "knn" | "k_nn":
                self.logger.info("Using k-nn classifier")
                mdl = skl.neighbors.KNeighborsClassifier(
                    n_neighbors=max(25, int(0.2 * sum(train_valid))), n_jobs=-1
                )
            case "xgboost":
                self.logger.info("Using XGBoost classifier")
                mdl = boosters.xgboost()
            case _:
                self.logger.info("Using (default) lightGBM classifier")
                mdl = boosters.lightgbm()

        fit_kwargs = dict()
        estimator = str(self.estimator_type).lower()
        if estimator in EVAL_SET_ESTIMATORS and tuning_valid.any():
            # stopped early on the tuning split, predicting from the best round
            fit_kwargs = boosters.fit_kwargs(
                mdl, self.features["tuning"][tuning_valid], tuning_label[tuning_valid]
            )

        mdl.fit(
            X=self.features["train"][train_valid],
            y=train_label[train_valid],
            **fit_kwargs,
        )

        scores = np.nan * np.ones_like(held_out_valid)
        scores[held_out_valid] = mdl.predict_proba(
            X=self.features["held_out"][held_out_valid]
        )[:, 1]

        return scores

    def score(self) -> dict[str, np.ndarray]:
        res = dict()
        for tt in tqdm.tqdm(self.grokked_outcome_tokens, position=0):
            res[f"{tt}_rep_score"] = self.score_label(target_token=tt)

        return res

    def save_all(self, verbose: bool = False) -> None:
        (
            df_res := self.labels["held_out"].with_columns(pl.from_dict(self.score()))
        ).sink_parquet(self.output_home)

        if verbose:
            self.logger.summarize_preds(df_res, self.grokked_outcome_tokens)


if __name__ == "__main__":
    self = RepBasedScorer()
    self.save_all(verbose=True)
    # breakpoint()
