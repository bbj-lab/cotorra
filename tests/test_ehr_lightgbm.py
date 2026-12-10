#!/usr/bin/env python3

"""tests for cotorra.ehr_lightgbm and the baseline built on it"""

import datetime
import json
import shutil
import urllib.parse

import lightgbm as lgb
import numpy as np
import optuna
import polars as pl
import pytest
from helpers import LIBOMP_HINT, base_scoring_cfg, write_cfg
from sklearn.metrics import roc_auc_score

from cotorra import ehr_lightgbm as el
from cotorra.baselines import LightGBMEHRScorer

SPLITS = ("train", "tuning", "held_out")
T0 = datetime.datetime(2020, 1, 1)


def h(hours: float) -> datetime.datetime:
    return T0 + datetime.timedelta(hours=hours)


@pytest.fixture(scope="module")
def lightgbm_usable(boosters_usable) -> None:
    """skips a test that fits LightGBM where the fit would segfault, ending the
    session (see `helpers.LIBOMP_HINT`), as the other boosters' tests do"""
    if not boosters_usable["lightGBM"]:
        pytest.skip(LIBOMP_HINT)


def toy_events() -> tuple[pl.DataFrame, np.ndarray]:
    """
    two pasts, each 10 hours long: row 0 measures `LAB//a` four times (two at
    one instant) and has `EV//x` twice; row 1 has `EV//x` once and `EV//y`
    """
    rows = [
        # id, kind, value, hours after the start, order
        (0, "LAB//a", 1.0, 1.0, 0),
        (0, "LAB//a", 5.0, 3.0, 1),
        (0, "EV//x", None, 3.0, 2),
        (0, "LAB//a", 2.0, 8.0, 3),
        (0, "LAB//a", 4.0, 8.0, 4),
        (0, "EV//x", None, 9.5, 5),
        (1, "EV//x", None, 2.0, 0),
        (1, "EV//y", None, 7.0, 1),
    ]
    events = pl.DataFrame(
        rows, schema=["id", "kind", "value", "at", "order"], orient="row"
    ).select(
        pl.col("id").cast(pl.UInt32),
        "kind",
        pl.col("value").cast(pl.Float64),
        rec=10.0 - pl.col("at"),
        time=pl.lit(T0) + pl.duration(minutes=(pl.col("at") * 60).cast(pl.Int64)),
        order=pl.col("order").cast(pl.UInt32),
    )
    return events, np.array([10.0, 10.0])


def column(X, names, name):
    return X[:, names.index(name)]


def test_summary_features_are_each_codes_statistics_over_the_whole_past():
    events, hours = toy_events()
    X, names = el.ehr_features(
        events, hours, ["LAB//a"], ["EV//x", "EV//y"], "summary", 5.0
    )
    assert X.dtype == np.float32
    assert names[:4] == list(el.AGGREGATES)
    assert len(names) == 4 + 10 + 2 * 3 == X.shape[1]
    np.testing.assert_array_equal(X[:, :4], [[6, 2, 4, 10], [2, 2, 2, 10]])

    # LAB//a 1, 5, 2, 4 at 9, 7, 2 and 2 hours before the threshold: the latest
    # is the last of the two at one instant, in the rows' order
    a = {s: column(X, names, f"LAB//a__full__{s}") for s in el.NUMERIC_STATISTICS}
    expected = dict(
        count=4,
        mean=3.0,
        std=np.std([1, 5, 2, 4]),
        min=1,
        max=5,
        median=3.0,
        latest_observed=4,
        delta=3,
        first_recency=9,
        recency=2,
    )
    for stat, value in expected.items():
        assert a[stat][0] == pytest.approx(value), stat
    # row 1 lacks it: a count of 0, all else missing
    assert a["count"][1] == 0
    assert all(np.isnan(a[s][1]) for s in el.NUMERIC_STATISTICS if s != "count")

    x = {s: column(X, names, f"EV//x__full__{s}") for s in el.OCCURRENCE_STATISTICS}
    np.testing.assert_array_equal(x["count"], [2, 1])
    np.testing.assert_array_equal(x["first_recency"], [7, 8])
    np.testing.assert_array_equal(x["recency"], [0.5, 8])
    y = {s: column(X, names, f"EV//y__full__{s}") for s in el.OCCURRENCE_STATISTICS}
    assert y["count"][0] == 0 and np.isnan(y["recency"][0])
    assert y["recency"][1] == 3


def test_visit_halves_split_each_past_a_fixed_span_before_its_threshold():
    """an event exactly `split_hours` before the threshold is recent"""
    events, hours = toy_events()
    X, names = el.ehr_features(
        events, hours, ["LAB//a"], ["EV//x", "EV//y"], "visit_halves", 7.0
    )
    assert len(names) == 4 + 3 * 10 + 2 * 3 * 3 == X.shape[1]
    full, _ = el.ehr_features(
        events, hours, ["LAB//a"], ["EV//x", "EV//y"], "summary", 7.0
    )
    np.testing.assert_array_equal(
        X[:, [names.index(n) for n in names if "__full__" in n or "__sample__" in n]],
        full,
    )
    # LAB//a at 9 hours before is earlier; at 7 (exactly the split) and 2, recent
    assert column(X, names, "LAB//a__earlier__count")[0] == 1
    assert column(X, names, "LAB//a__earlier__latest_observed")[0] == 1
    assert column(X, names, "LAB//a__recent__count")[0] == 3
    assert column(X, names, "LAB//a__recent__mean")[0] == pytest.approx(11 / 3)
    assert column(X, names, "LAB//a__recent__first_recency")[0] == 7
    # row 1's EV//x, 8 hours before, has no recent part
    assert column(X, names, "EV//x__recent__count")[1] == 0
    assert np.isnan(column(X, names, "EV//x__recent__recency")[1])
    assert column(X, names, "EV//x__earlier__recency")[1] == 8


def test_kinds_outside_the_vocabulary_are_left_out_of_every_feature():
    events, hours = toy_events()
    X, names = el.ehr_features(events, hours, ["LAB//a"], ["EV//x"], "summary", 5.0)
    assert not any("EV//y" in n for n in names)
    # row 1's totals count only its EV//x
    np.testing.assert_array_equal(X[1, :3], [1, 1, 1])


def test_a_past_without_events_has_zero_counts_and_its_window():
    events, hours = toy_events()
    X, names = el.ehr_features(
        events, np.array([10.0, 10.0, 3.0]), ["LAB//a"], ["EV//x"], "summary", 5.0
    )
    np.testing.assert_array_equal(X[2, :4], [0, 0, 0, 3])
    assert column(X, names, "EV//x__full__count")[2] == 0


def test_events_are_fused_timed_back_from_the_threshold_and_windowed():
    """a measured code's finite values, any other code joined to its text
    value; each window from the earlier of its first token and first event"""
    table = pl.LazyFrame(
        {
            "subject_id": ["s0", "s1"],
            "times": [[h(1), h(2), h(6), h(8)], [h(0), h(4)]],
            "tokens_past": [[1, 2, 3], [1]],
        },
        schema_overrides={"times": pl.List(pl.Datetime("us"))},
    )
    past = pl.LazyFrame(
        {
            "time": [h(0), h(2), h(6), h(6), h(0)],
            "code": ["LAB//a", "LAB//a", "ASMT//cam", "LAB//a", "RESP//imv"],
            "numeric_value": [1.0, np.nan, None, 3.0, None],
            "text_value": [None, None, "yes", None, None],
            "id": [0, 0, 0, 0, 1],
        },
        schema_overrides={"time": pl.Datetime("us"), "numeric_value": pl.Float32},
    ).with_columns(pl.col("id").cast(pl.UInt32))
    events, hours = el.ehr_events(table, past, measured={"LAB//a"})
    assert sorted(events.select("id", "kind", "value", "rec").rows()) == [
        (0, "ASMT//cam_yes", None, 0.0),
        (0, "LAB//a", 1.0, 6.0),
        (0, "LAB//a", 3.0, 0.0),
        (1, "RESP//imv", None, 0.0),
    ]
    # row 0 starts at its event at 0h, before its first token at 1h, and cuts
    # at its third token, 6h; row 1 has one token, so a window of nothing
    np.testing.assert_array_equal(hours, [6.0, 0.0])


def test_logit_mean_averages_on_the_logit_scale_and_clips():
    p = el.logit_mean([np.array([0.5, 0.9, 0.0]), np.array([0.5, 0.1, 1.0])])
    np.testing.assert_allclose(p, [0.5, 0.5, 0.5])
    np.testing.assert_allclose(el.logit_mean([np.array([0.2])]), [0.2])
    assert np.isfinite(el.logit_mean([np.array([0.0])])).all()


def separable(n: int, rng, signal: bool) -> tuple[np.ndarray, np.ndarray]:
    y = (rng.random(n) < 0.3).astype(float)
    X = rng.normal(size=(n, 3)).astype(np.float32)
    if signal:
        X[:, 0] += 2 * y
    return X, y


@pytest.fixture(scope="module")
def searched(lightgbm_usable):
    """eight trials of a search between a representation that carries the
    outcome and one that doesn't"""
    rng = np.random.default_rng(0)
    features, labels = {"good": {}, "noise": {}}, {}
    for s, n in (("train", 600), ("tuning", 300), ("held_out", 300)):
        X, y = separable(n, rng, signal=True)
        features["good"][s] = X
        features["noise"][s] = separable(n, rng, signal=False)[0]
        labels[s] = y
    predictions, record, models = el.search(features, labels, n_trials=8, n_jobs=1)
    return predictions, record, labels, features, models


def test_search_tries_each_representation_first_and_picks_the_one_that_works(searched):
    predictions, record, labels, *_ = searched
    trials = record["trials"]
    assert [t["representation"] for t in trials[:2]] == ["good", "noise"]
    assert len(trials) == 8
    assert record["representation"] == "good"
    assert roc_auc_score(labels["held_out"], predictions) > 0.85
    assert ((predictions > 0) & (predictions < 1)).all()


def test_search_averages_the_best_five_of_the_winning_representation(searched):
    _, record, *_ = searched
    good = sorted(
        (t for t in record["trials"] if t["representation"] == "good"),
        key=lambda t: (-t["tuning_auroc"], t["number"]),
    )
    assert record["members"] == [t["number"] for t in good[: el.ENSEMBLE_SIZE]]
    for t in record["trials"]:
        assert 1 <= t["best_iteration"] <= el.MAX_BOOST_ROUNDS
        assert 0.01 <= t["learning_rate"] <= 0.2
        assert 8 <= t["num_leaves"] <= 200
        assert 1.0 <= t["scale_pos_weight"]


def test_search_is_reproducible(searched):
    predictions, record, labels, *_ = searched
    rng = np.random.default_rng(0)
    features = {"good": {}, "noise": {}}
    for s, n in (("train", 600), ("tuning", 300), ("held_out", 300)):
        features["good"][s] = separable(n, rng, signal=True)[0]
        features["noise"][s] = separable(n, rng, signal=False)[0]
    again, record_again, _ = el.search(features, labels, n_trials=8, n_jobs=1)
    np.testing.assert_array_equal(predictions, again)
    assert record == record_again


def test_search_returns_the_members_models_which_make_its_predictions(searched):
    predictions, record, _, features, models = searched
    assert 1 <= len(models) == len(record["members"]) <= el.ENSEMBLE_SIZE
    by_number = {t["number"]: t for t in record["trials"]}
    for b, m in zip(models, record["members"]):
        assert b.current_iteration() == by_number[m]["best_iteration"]
    np.testing.assert_array_equal(
        el.predict(models, features["good"]["held_out"]), predictions
    )
    assert all("model" not in t for t in record["trials"])


def test_lightgbm_names_clear_what_lightgbm_refuses_and_stay_distinct(lightgbm_usable):
    names = ["A//x_(3,_then)", "A//x_(3:_then)", "plain", 'q"{[]}" r']
    clean = el.lightgbm_names(names)
    assert clean == ["A//x_(3__then)", "A//x_(3__then)__2", "plain", "q_______r"]
    X = np.random.default_rng(0).normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(float)
    b = lgb.train(
        dict(verbosity=-1, min_data_in_leaf=1), lgb.Dataset(X, y, feature_name=clean), 2
    )
    assert b.feature_name() == clean


def test_search_takes_names_lightgbm_would_refuse(searched):
    _, _, labels, features, _ = searched
    names = {"good": ["a,b", "c", "d"], "noise": ["e", "f:g", "h"]}
    _, _, models = el.search(
        features, labels, n_trials=2, n_jobs=1, feature_names=names
    )
    assert models[0].feature_name() == el.lightgbm_names(names["good"])


def test_search_predicts_for_an_empty_held_out_split(searched):
    """lightgbm's `Booster.predict` takes no rows, where its `predict_proba`
    raises"""
    _, _, labels, features, _ = searched
    empty = {rep: f | {"held_out": f["held_out"][:0]} for rep, f in features.items()}
    predictions, record, models = el.search(empty, labels, n_trials=2, n_jobs=1)
    assert predictions.shape == (0,)
    assert len(models) == len(record["members"]) >= 1


def test_a_tie_goes_to_the_earliest_trial(monkeypatch, lightgbm_usable):
    """every trial ties (the features are constant), so the first, which tries
    the first representation, picks it"""
    rng = np.random.default_rng(1)
    labels = {s: (rng.random(200) < 0.5).astype(float) for s in SPLITS}
    flat = {s: np.zeros((200, 2), np.float32) for s in SPLITS}
    _, record, _ = el.search({"b": flat, "a": flat}, labels, n_trials=4, n_jobs=1)
    assert record["representation"] == "b"
    assert record["members"] == [0, 2] or record["members"][0] == 0


def test_a_long_search_lets_go_of_models_that_cant_make_the_ensemble(searched):
    """
    past `ENSEMBLE_SIZE` trials of a representation, the search lets go of the
    model of each trial ranked below its best few, to bound the memory; a later
    trial only pushes those further down, so no member loses its model: the
    boosters returned still make the search's predictions
    """
    _, _, labels, features, _ = searched
    good = {"good": features["good"]}
    n_trials = el.ENSEMBLE_SIZE + 2
    predictions, record, models = el.search(good, labels, n_trials=n_trials, n_jobs=1)
    ranked = sorted(record["trials"], key=lambda t: (-t["tuning_auroc"], t["number"]))
    assert len(ranked) == n_trials
    assert record["members"] == [t["number"] for t in ranked[: el.ENSEMBLE_SIZE]]
    assert len(models) == el.ENSEMBLE_SIZE
    np.testing.assert_array_equal(
        el.predict(models, good["good"]["held_out"]), predictions
    )


def test_a_search_shorter_than_its_representations_queues_none_first(
    searched, monkeypatch
):
    """with fewer trials than representations, they can't each be tried first,
    so none is queued and every trial draws its representation"""
    _, _, labels, features, _ = searched
    monkeypatch.setattr(
        optuna.Study, "enqueue_trial", lambda *a, **k: pytest.fail("queued")
    )
    predictions, record, models = el.search(features, labels, n_trials=1, n_jobs=1)
    [trial] = record["trials"]
    assert trial["representation"] in features
    assert record["representation"] == trial["representation"]
    assert record["members"] == [0] and len(models) == 1
    assert predictions.shape == labels["held_out"].shape


# ------------------------------------------------------------- the scorer


def write_meds(home, target_token: str) -> None:
    """every subject's meds: a shared measurement and event at its first time,
    and a measurement of 1 (else 0) for the rows that go on to the outcome, so
    that it alone tells them apart (as in test_baselines)"""
    schema = pl.read_parquet_schema(home / "meds.parquet")
    frames = []
    for split in SPLITS:
        first = pl.read_parquet(home / f"{split}_for_inference.parquet").select(
            "subject_id",
            time=pl.col("times").list.first(),
            picked=pl.col(f"{target_token}_future"),
        )
        frames += [
            first.with_columns(code=pl.lit("VTL//shared"), numeric_value=pl.lit(1.0)),
            first.with_columns(
                code=pl.lit("RESP//shared"), numeric_value=pl.lit(None, pl.Float64)
            ),
            first.with_columns(
                code=pl.lit("LAB-RES//marker"),
                numeric_value=pl.col("picked").cast(pl.Float64),
            ),
        ]
    pl.concat(
        f.select(
            "subject_id",
            "time",
            "code",
            "numeric_value",
            text_value=pl.lit(None, dtype=pl.String),
        )
        for f in frames
    ).cast(schema).write_parquet(home / "meds.parquet")


@pytest.fixture(scope="module")
def marked_home(processed, target_token, tmp_path_factory):
    home = tmp_path_factory.mktemp("lightgbm-ehr-marked")
    shutil.copytree(processed, home, dirs_exist_ok=True)
    write_meds(home, target_token)
    return home


@pytest.fixture(scope="module")
def single_token_cfg_path(target_token, tmp_path_factory):
    return write_cfg(
        tmp_path_factory.mktemp("single-token-cfg") / "scoring.yaml",
        base_scoring_cfg(score={"target_tokens": [target_token]}),
    )


@pytest.fixture(scope="module")
def scorer(marked_home, single_token_cfg_path, tmp_path_factory):
    """the marked data's baseline, its leaves let down to a row, as the search
    space's floor of 10 leaves no split on the synthetic train split (as
    `tiny_split_leaves` does for the other boosters)"""
    suggest = el.suggest

    def tiny(*args, **kwargs):
        rep, params = suggest(*args, **kwargs)
        return rep, params | dict(min_data_in_leaf=1, min_sum_hessian_in_leaf=1e-3)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(el, "suggest", tiny)
        yield from _scorer(marked_home, single_token_cfg_path, tmp_path_factory)


def _scorer(marked_home, single_token_cfg_path, tmp_path_factory):
    yield LightGBMEHRScorer(
        scoring_cfg=single_token_cfg_path,
        processed_data_home=marked_home,
        output_home=tmp_path_factory.mktemp("lightgbm-ehr-scores"),
        n_trials=4,
        n_jobs=1,
    )


def test_the_scorer_builds_both_representations_for_every_split(scorer):
    for rep, width in (("summary", 4 + 2 * 10 + 3), ("visit_halves", 4 + 2 * 30 + 9)):
        shapes = {s: scorer.features[rep][s].shape for s in SPLITS}
        assert {w for _, w in shapes.values()} == {width}, rep
        for s in SPLITS:
            n = pl.scan_parquet(scorer.home(s) / f"{s}_for_inference.parquet")
            assert shapes[s][0] == n.select(pl.len()).collect().item()


def test_the_scorer_finds_the_marker_and_saves_its_trials(
    scorer, marked_home, target_token, lightgbm_usable
):
    scorer.save_all()
    df = pl.read_parquet(scorer.output_home)
    scores = df[f"{target_token}_lightgbm_ehr_score"].to_numpy()
    valid = ~df[f"{target_token}_past"].to_numpy()
    assert np.isnan(scores[~valid]).all()
    y = df[f"{target_token}_future"].to_numpy()[valid]
    assert roc_auc_score(y, scores[valid]) > 0.9
    record = json.loads(scorer.output_home.with_suffix(".trials.json").read_text())
    assert len(record[target_token]["trials"]) == 4
    assert scorer.output_home.name == "scores-lightgbm-ehr-lightGBM.parquet"


def test_the_saved_ensemble_reloads_and_reproduces_the_scores(
    scorer, target_token, lightgbm_usable
):
    scorer.save_all()
    home = scorer.output_home.with_suffix(".models") / urllib.parse.quote(
        target_token, safe=""
    )
    boosters, meta = el.load_ensemble(home)
    record = scorer.trials[target_token]
    assert meta["representation"] == record["representation"]
    assert meta["members"] == record["members"] and len(boosters) == len(
        record["members"]
    )
    assert meta["split_hours"] == scorer.split_hours
    assert boosters[0].feature_name() == el.lightgbm_names(meta["feature_names"])
    df = pl.read_parquet(scorer.output_home)
    valid = ~df[f"{target_token}_past"].to_numpy()
    X = scorer.features[meta["representation"]]["held_out"][valid]
    np.testing.assert_allclose(
        el.predict(boosters, X),
        df[f"{target_token}_lightgbm_ehr_score"].to_numpy()[valid],
        rtol=1e-12,
        atol=0,
    )


def test_outcomes_alike_but_for_a_slash_keep_their_own_ensembles(
    scorer, target_token, lightgbm_usable, monkeypatch, tmp_path
):
    """each outcome's directory is named by its token percent-encoded, where
    one with each `/` as `_` saved `LABEL//a_b`'s ensemble over `LABEL//a/b`'s"""
    monkeypatch.setattr(scorer, "models", {})
    monkeypatch.setattr(scorer, "trials", {})
    scorer.score_label(target_token)
    tokens = ("LABEL//a/b", "LABEL//a_b")
    for attr in ("models", "trials"):
        fitted = getattr(scorer, attr)[target_token]
        monkeypatch.setattr(scorer, attr, dict.fromkeys(tokens, fitted))
    scorer.save_models(tmp_path)
    names = [urllib.parse.quote(t, safe="") for t in tokens]
    assert names == ["LABEL%2F%2Fa%2Fb", "LABEL%2F%2Fa_b"]
    assert sorted(p.name for p in tmp_path.iterdir()) == names
    for token, name in zip(tokens, names):
        boosters, meta = el.load_ensemble(tmp_path / name)
        assert meta["target_token"] == token
        assert len(boosters) == len(meta["members"])


def test_an_outcome_every_held_out_past_holds_is_scored_nan_fitting_nothing(
    scorer, target_token, monkeypatch, logged_warnings
):
    """as the other baselines score it: with no held-out row left to score, the
    search's trials would be fit for nothing"""
    monkeypatch.setitem(
        scorer.labels,
        "held_out",
        scorer.labels["held_out"].with_columns(
            pl.lit(True).alias(f"{target_token}_past")
        ),
    )
    monkeypatch.setattr(el, "search", lambda *a, **k: pytest.fail("searched"))
    scores = scorer.score_label(target_token)
    n = scorer.labels["held_out"].select(pl.len()).collect().item()
    assert scores.shape == (n,) and np.isnan(scores).all()
    assert (
        f"Scoring {target_token} nan, fitting nothing: no held-out row's past "
        "lacks it" in logged_warnings
    )


@pytest.mark.parametrize("split", ["train", "tuning"])
def test_a_split_of_one_class_scores_nan_and_fits_nothing(scorer, split, monkeypatch):
    """as the other baselines leave an outcome unfit on a train split of one
    class; the search, picking trials by the tuning split's AUROC, needs both
    classes there too"""
    target = "DSCG//expired"
    real = scorer.labels[split]
    monkeypatch.setitem(
        scorer.labels, split, real.with_columns(pl.lit(False).alias(f"{target}_future"))
    )
    monkeypatch.setattr(el, "search", lambda *a, **k: pytest.fail("searched"))
    scores = scorer.score_label(target)
    assert np.isnan(scores).all()


def test_the_scorer_needs_meds(processed, single_token_cfg_path, tmp_path):
    home = tmp_path / "no-meds"
    shutil.copytree(processed, home)
    (home / "meds.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="meds.parquet"):
        LightGBMEHRScorer(scoring_cfg=single_token_cfg_path, processed_data_home=home)
