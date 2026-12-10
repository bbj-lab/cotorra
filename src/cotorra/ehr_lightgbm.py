#!/usr/bin/env python3

"""
the LightGBM baseline of Steinberg, Ahmed and Wornow, "A Simple LightGBM
Baseline Beats Most Deep Learning Methods for Structured EHR Prediction" (ML4H
2026, Proceedings track; code, with no license, at
github.com/KineticSystems/lightgbm-ehr-baseline), reimplemented for cocoa's
meds.parquet from its documented protocol, none of its code copied: per-code
summary statistics of each timeline's past, searched jointly with LightGBM's
hyperparameters, the top five trials averaged
"""

import collections
import collections.abc
import logging
import re
import typing

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

# the statistics of a code with a value, and of one without (an occurrence);
# timing is measured back from the threshold, never forward from the window's
# start, so that it means the same for pasts of any length
NUMERIC_STATISTICS = (
    "count",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "latest_observed",
    "delta",
    "first_recency",
    "recency",
)
OCCURRENCE_STATISTICS = ("count", "first_recency", "recency")
# totals over a past's events, leading every representation
AGGREGATES = (
    "__sample__event_count",
    "__sample__code_count",
    "__sample__distinct_time_count",
    "__sample__window_hours",
)
# the segments each representation summarizes the past over: all of it, or
# also its earlier and recent parts, split a fixed span before the threshold
SEGMENTS = {"summary": ("full",), "visit_halves": ("full", "earlier", "recent")}

N_TRIALS = 50
ENSEMBLE_SIZE = 5
MAX_BOOST_ROUNDS = 5000
EARLY_STOPPING_ROUNDS = 100
LOGIT_EPSILON = 1e-7


def ehr_events(
    table: pl.LazyFrame, past: pl.LazyFrame, measured: collections.abc.Collection[str]
) -> tuple[pl.DataFrame, np.ndarray]:
    """
    `past` (`past_meds`' rows of `table`'s timelines) as events: `id` (the
    table's row), `kind` (a `measured` code, or any other code joined to its
    text value, as `tsfresh_points` makes them), `value` (a measured code's
    finite value; null for an occurrence), `rec` (hours before the threshold)
    and `time`; and each row's window, in hours, from its first event or token
    (whichever is earlier) to its threshold
    """
    windows = table.select(
        start=pl.col("times").list.first(),
        cut=pl.col("times").list.head(pl.col("tokens_past").list.len()).list.last(),
    ).with_row_index("id")
    is_measured = pl.col("code").is_in(list(measured))
    events = (
        pl.concat(
            [
                past.with_row_index("order")
                .filter(is_measured, pl.col("numeric_value").is_finite())
                .select(
                    "id",
                    "time",
                    "order",
                    kind="code",
                    value=pl.col("numeric_value").cast(pl.Float64),
                ),
                past.with_row_index("order")
                .filter(~is_measured)
                .select(
                    "id",
                    "time",
                    "order",
                    kind=pl.concat_str(
                        "code", "text_value", separator="_", ignore_nulls=True
                    ),
                    value=pl.lit(None, dtype=pl.Float64),
                ),
            ]
        )
        .join(windows.select("id", "cut"), on="id")
        .with_columns(rec=(pl.col("cut") - pl.col("time")).dt.total_seconds() / 3600)
        .drop("cut")
        .collect()
    )
    first = events.group_by("id").agg(first=pl.col("time").min())
    w = (
        windows.collect()
        .join(first, on="id", how="left")
        .with_columns(start=pl.min_horizontal("start", "first"))
        .sort("id")
    )
    hours = ((w["cut"] - w["start"]).dt.total_seconds() / 3600).fill_null(0)
    return events, hours.to_numpy().astype(np.float64)


def ehr_features(
    events: pl.DataFrame,
    hours: np.ndarray,
    numeric_kinds: collections.abc.Sequence[str],
    occurrence_kinds: collections.abc.Sequence[str],
    representation: str,
    split_hours: float,
) -> tuple[np.ndarray, list[str]]:
    """
    a float32 matrix with a row for each of `hours`' timelines (`events`' ids):
    `AGGREGATES` over its events of the given kinds, then for each numeric kind
    and each of the representation's segments `NUMERIC_STATISTICS`, then for
    each occurrence kind `OCCURRENCE_STATISTICS`; a segment without the kind
    has a count of 0 and its other statistics missing. `visit_halves` splits a
    past `split_hours` before its threshold (all of a shorter past is recent)
    """
    segments = SEGMENTS[representation]
    n = len(hours)
    kinds = [*numeric_kinds, *occurrence_kinds]
    ev = events.filter(pl.col("kind").is_in(kinds)).sort("id", "kind", "time", "order")
    # aggregates
    agg = np.zeros((n, len(AGGREGATES)), np.float32)
    totals = ev.group_by("id").agg(
        e=pl.len(), c=pl.col("kind").n_unique(), t=pl.col("time").n_unique()
    )
    ids = totals["id"].to_numpy()
    agg[ids, 0], agg[ids, 1], agg[ids, 2] = (
        totals["e"].to_numpy(),
        totals["c"].to_numpy(),
        totals["t"].to_numpy(),
    )
    agg[:, 3] = hours
    by_segment = {
        "full": ev,
        "earlier": ev.filter(pl.col("rec") > split_hours),
        "recent": ev.filter(pl.col("rec") <= split_hours),
    }
    blocks, names = [agg], list(AGGREGATES)
    for kinds_, stats, numeric in (
        (numeric_kinds, NUMERIC_STATISTICS, True),
        (occurrence_kinds, OCCURRENCE_STATISTICS, False),
    ):
        pos = {k: i for i, k in enumerate(kinds_)}
        width = len(segments) * len(stats)
        block = np.full((n, len(kinds_) * width), np.nan, np.float32)
        block.reshape(n, len(kinds_), len(segments), len(stats))[..., 0] = 0
        for s, seg in enumerate(segments):
            g = by_segment[seg].filter(pl.col("kind").is_in(list(kinds_)))
            v, r = pl.col("value"), pl.col("rec")
            exprs = [pl.len().alias("count")]
            if numeric:
                exprs += [
                    v.mean().alias("mean"),
                    v.std(ddof=0).alias("std"),
                    v.min().alias("min"),
                    v.max().alias("max"),
                    v.median().alias("median"),
                    v.last().alias("latest_observed"),
                    (v.last() - v.first()).alias("delta"),
                ]
            exprs += [r.first().alias("first_recency"), r.last().alias("recency")]
            st = g.group_by("id", "kind", maintain_order=True).agg(exprs)
            if st.height == 0:
                continue
            rows = st["id"].to_numpy()
            base = st["kind"].replace_strict(
                pos, return_dtype=pl.Int64
            ).to_numpy() * width + s * len(stats)
            for j, name in enumerate(stats):
                block[rows, base + j] = st[name].to_numpy().astype(np.float32)
        blocks.append(block)
        names += [
            f"{k}__{seg}__{st}" for k in kinds_ for seg in segments for st in stats
        ]
    return np.concatenate(blocks, axis=1), names


def suggest(trial, representations, negative_to_positive: float) -> tuple[str, dict]:
    """a trial's representation and LightGBM parameters, from the protocol's
    search space (its floors keep the validation argmax off degenerate fits)"""
    representation = trial.suggest_categorical("representation", representations)
    params = dict(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
        num_leaves=trial.suggest_int("num_leaves", 8, 200, log=True),
        max_depth=12,
        min_data_in_leaf=trial.suggest_int("min_child_samples", 10, 200, log=True),
        min_sum_hessian_in_leaf=trial.suggest_float(
            "min_child_weight", 1e-3, 10.0, log=True
        ),
        bagging_fraction=trial.suggest_float("subsample", 0.60, 1.0),
        bagging_freq=1,
        feature_fraction=trial.suggest_float("colsample_bytree", 0.60, 1.0),
        lambda_l1=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        lambda_l2=trial.suggest_float("reg_lambda", 1e-8, 100.0, log=True),
    )
    upper = max(1.0, float(negative_to_positive))
    params["scale_pos_weight"] = (
        1.0
        if upper == 1.0
        else trial.suggest_float("scale_pos_weight", 1.0, upper, log=True)
    )
    return representation, params


def logit_mean(predictions: collections.abc.Sequence[np.ndarray]) -> np.ndarray:
    """the probability at the mean of the members' logits"""
    p = np.clip(np.asarray(predictions, np.float64), LOGIT_EPSILON, 1 - LOGIT_EPSILON)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)).mean(axis=0)))


def search(
    features: dict[str, dict[str, np.ndarray]],
    labels: dict[str, np.ndarray],
    n_trials: int = N_TRIALS,
    n_jobs: int = -1,
    seed: int = 0,
    logger: logging.Logger | None = None,
    feature_names: dict[str, list[str]] | None = None,
) -> tuple[np.ndarray, dict[str, typing.Any], list[lgb.Booster]]:
    """
    the protocol's search for one outcome: `n_trials` random draws (each
    representation first, once) of a representation in `features` (split ->
    matrix, rows already those to fit and score) and LightGBM's parameters, fit
    on train and stopped early on the tuning split's AUROC; the representation
    of the best trial by that AUROC, and the held-out predictions averaged on
    the logit scale over its `ENSEMBLE_SIZE` best trials there. Returns those
    predictions, a record of the trials, and the members' boosters (cut at
    their best iterations; their features named by `feature_names`, by
    representation, if given)
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    representations = tuple(features)
    y_train, y_tuning = labels["train"], labels["tuning"]
    fixed = dict(
        objective="binary",
        metric="auc",
        max_bin=255,
        min_gain_to_split=0.0,
        use_missing=True,
        feature_pre_filter=False,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        num_threads=0 if n_jobs == -1 else n_jobs,
        seed=seed,
    )
    datasets = {}
    for rep in representations:
        train = lgb.Dataset(
            features[rep]["train"],
            y_train,
            params=fixed,
            free_raw_data=False,
            feature_name=(
                lightgbm_names(feature_names[rep])
                if feature_names and rep in feature_names
                else "auto"
            ),
        )
        datasets[rep] = (
            train,
            lgb.Dataset(features[rep]["tuning"], y_tuning, reference=train),
        )
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.RandomSampler(seed=seed)
    )
    if n_trials >= len(representations):
        for rep in representations:
            study.enqueue_trial({"representation": rep})
    ratio = (len(y_train) - y_train.sum()) / max(1, y_train.sum())
    trials = []
    for number in range(n_trials):
        trial = study.ask()
        rep, params = suggest(trial, representations, ratio)
        train, tuning = datasets[rep]
        booster = lgb.train(
            {**fixed, **params},
            train,
            num_boost_round=MAX_BOOST_ROUNDS,
            valid_sets=[tuning],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        it = booster.best_iteration
        auc = roc_auc_score(
            y_tuning, booster.predict(features[rep]["tuning"], num_iteration=it)
        )
        study.tell(trial, auc)
        trials.append(
            dict(
                number=number,
                representation=rep,
                tuning_auroc=float(auc),
                best_iteration=int(it),
                held_out=booster.predict(features[rep]["held_out"], num_iteration=it),
                model=booster.model_to_string(num_iteration=it),
                **params,
            )
        )
        # only a trial among its representation's best ENSEMBLE_SIZE so far can
        # end up a member: the others' models are let go, to bound the memory
        ranked = sorted(
            (t for t in trials if t["representation"] == rep),
            key=lambda t: (-t["tuning_auroc"], t["number"]),
        )
        for t in ranked[ENSEMBLE_SIZE:]:
            t.pop("model", None)
        if logger is not None:
            logger.info(
                f"trial {number + 1}/{n_trials}: {rep}, tuning AUROC {auc:.4f} "
                f"after {it} rounds"
            )
    # the best trial (earliest on a tie) picks the representation; its best
    # trials there are averaged
    best = min(trials, key=lambda t: (-t["tuning_auroc"], t["number"]))
    members = sorted(
        (t for t in trials if t["representation"] == best["representation"]),
        key=lambda t: (-t["tuning_auroc"], t["number"]),
    )[:ENSEMBLE_SIZE]
    record = dict(
        representation=best["representation"],
        members=[t["number"] for t in members],
        trials=[
            {k: v for k, v in t.items() if k not in ("held_out", "model")}
            for t in trials
        ],
    )
    return (
        logit_mean([t["held_out"] for t in members]),
        record,
        [lgb.Booster(model_str=t["model"]) for t in members],
    )


def lightgbm_names(names: collections.abc.Sequence[str]) -> list[str]:
    """`names` as LightGBM takes them: it refuses JSON's special characters in a
    feature's name (a code's text value can hold a comma) and rewrites
    whitespace, so each becomes `_`, a name made a duplicate by that numbered"""
    out, seen = [], collections.Counter()
    for name in names:
        clean = re.sub(r'[,:\[\]{}"\s]', "_", name)
        seen[clean] += 1
        out.append(clean if seen[clean] == 1 else f"{clean}__{seen[clean]}")
    return out


def predict(
    boosters: collections.abc.Sequence[lgb.Booster], X: np.ndarray
) -> np.ndarray:
    """an ensemble's predictions (`search`'s members, or `load_ensemble`'s) for
    the rows of a feature matrix of its representation"""
    return logit_mean([b.predict(X) for b in boosters])


def load_ensemble(home) -> tuple[list[lgb.Booster], dict[str, typing.Any]]:
    """an outcome's saved ensemble (`LightGBMEHRScorer.save_all`'s
    `<scores>.models/<outcome, percent-encoded>/`): its members' boosters, in
    rank order, and what builds their features (`ensemble.json`)"""
    import json
    import pathlib

    home = pathlib.Path(home)
    meta = json.loads((home / "ensemble.json").read_text())
    boosters = [
        lgb.Booster(model_file=str(home / f"member_{k}.txt"))
        for k in range(len(meta["members"]))
    ]
    return boosters, meta
