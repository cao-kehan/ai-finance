"""Paired comparisons must use fixed samples, dates and explicit reference models."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.evaluation import compare_schedules, paired_sharpe, rank_ic
from ai_finance.experiment import fit_history_control, sequence_specs


def small_history():
    dates = pd.bdate_range("2020-01-02", periods=12)
    return pd.concat([
        pd.DataFrame({"date": dates, "ticker": tk, "mom_1": np.arange(12.0) + shift,
                      "vol_2": np.sin(np.arange(12) + shift), "fwd_ret": np.arange(12) / 100})
        for shift, tk in enumerate(["A", "B"])
    ], ignore_index=True)


def history_fit():
    frame = small_history()
    dates = sorted(frame.date.unique())
    train = frame[frame.date < dates[7]].copy()
    # Last two training features supply context for the first prediction.
    inputs = frame[frame.date >= dates[5]].drop(columns="fwd_ret").copy()
    return train, inputs, ["mom_1", "vol_2"]


def test_history_control_uses_same_sample_and_no_inference_targets():
    train, inputs, cols = history_fit()
    scores, meta = fit_history_control(train, inputs, cols, 3, 1.0)
    assert (meta["train_rows"], meta["test_rows"]) == (10, 10)
    assert (meta["today_width"], meta["history_width"]) == (2, 6)
    pd.testing.assert_frame_equal(scores["ridge_today"][["date", "ticker"]],
                                  scores["ridge_history"][["date", "ticker"]])
    assert scores["ridge_today"].date.min() > train.date.max()
    assert scores["ridge_history"].date.max() == inputs.date.max()


def test_today_arm_cannot_see_earlier_features_and_neither_arm_sees_future():
    train, inputs, cols = history_fit()
    base, _ = fit_history_control(train, inputs, cols, 3, 1.0)
    prior = inputs.copy()
    prior.loc[prior.date == prior.date.min(), "mom_1"] += 8
    changed, _ = fit_history_control(train, prior, cols, 3, 1.0)
    np.testing.assert_array_equal(changed["ridge_today"].score, base["ridge_today"].score)
    assert not np.allclose(changed["ridge_history"].score, base["ridge_history"].score)
    future = inputs.copy()
    future.loc[future.date == future.date.max(), cols] += 100
    after, _ = fit_history_control(train, future, cols, 3, 1.0)
    for name in base:
        earlier = base[name].date < future.date.max()
        np.testing.assert_array_equal(base[name].score[earlier], after[name].score[earlier])


def test_bad_training_cutoff_is_rejected():
    train, _, cols = history_fit()
    with pytest.raises(ValueError, match="overlap"):
        fit_history_control(train, train, cols, 3, 1.0)


def test_paired_statistics_count_ties_and_subtract_before_median():
    # Pairwise differences are +9, -1, 0. Difference of medians would be +7.
    stats = paired_sharpe([9, 1, 10], [0, 2, 10])
    assert stats == {"wins": 1, "ties": 1, "count": 3, "median_delta": 0.0}
    with pytest.raises(ValueError):
        paired_sharpe([1, 2], [1])
    with pytest.raises(ValueError):
        paired_sharpe([1, np.nan], [2, 3])


def test_control_baselines_and_offsets():
    df = small_history()
    close = pd.DataFrame({"A": np.arange(12.) + 20, "B": np.linspace(20, 19, 12)},
                         index=pd.DatetimeIndex(df.date.unique()))
    scores = df[["date", "ticker"]].assign(score=(df.ticker == "A").astype(float))
    opposite = scores.assign(score=1 - scores.score)
    data = {"linear": scores, "lstm": scores, "ridge_today": opposite, "ridge_history": scores}
    result = compare_schedules(data, close, [2, 4, 2])
    assert list(result) == ["2", "4"]
    for step, rows in result.items():
        assert rows["lstm"]["paired"]["ties"] == int(step)
        assert rows["ridge_history"]["reference"] == "ridge_today"
        assert rows["ridge_history"]["paired"]["wins"] == int(step)


def test_icir_is_unannualized_and_undefined_for_zero_variance():
    dates = pd.bdate_range("2020-01-01", periods=3, name="date")
    df = pd.DataFrame({"date": dates.repeat(2), "ticker": ["A", "B"] * 3, "score": [2, 1] * 3})
    actual = pd.DataFrame({"A": [1., 1., 0.], "B": [0., 0., 1.]}, index=dates)
    stats = rank_ic(df, actual)
    assert stats["icir"] == pytest.approx((1 / 3) / np.std([1, 1, -1], ddof=1))
    actual.iloc[2] = actual.iloc[0]
    assert rank_ic(df, actual)["icir"] is None


def test_named_seeds_are_unique_and_quick_mode_uses_reference_only():
    cfg = {"seed": 42, "seq_extra_seeds": [43, 44]}
    specs = list(sequence_specs(cfg))
    assert len(specs) == len(set(s[0] for s in specs)) == 6
    assert list(sequence_specs(cfg, quick=True)) == [("lstm", "lstm", 42), ("gru", "gru", 42)]
    with pytest.raises(ValueError, match="distinct"):
        list(sequence_specs(dict(cfg, seq_extra_seeds=[42])))
