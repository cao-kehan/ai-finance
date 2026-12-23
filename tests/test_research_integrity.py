"""Hand-calculated regression cases for data availability and portfolio accounting."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.backtest import build_positions, performance_stats, run_backtest
from ai_finance.evaluation import buy_and_hold, rank_ic
from ai_finance.experiment import with_history
from ai_finance.labels import build_dataset, forward_returns, split_by_time
from ai_finance.models import fit_logistic, predict_scores
from ai_finance.sequence_models import build_sequences


def example():
    dates = pd.bdate_range("2025-01-02", periods=6, name="date")
    close = pd.DataFrame({"A": [5, 10, 11, 12, 13, 14], "B": [10] * 6}, index=dates)
    scores = pd.DataFrame(
        {"date": dates.repeat(2), "ticker": ["A", "B"] * 6, "score": [2, 1] * 6}
    )
    return close, scores


def test_probability_ranking_preserves_distinct_scores():
    train = pd.DataFrame({"mom_21": np.arange(30), "label": np.arange(30) // 10,
                          "fwd_ret": np.arange(30) / 1000})
    m, cols = fit_logistic(train)
    candidates = train[["mom_21"]].assign(date=pd.Timestamp("2025-01-02"), ticker=train.index)
    scores = predict_scores(m, cols, candidates).score
    assert scores.nunique() == len(train)
    assert scores.is_monotonic_increasing
    np.testing.assert_allclose(scores, m.predict_proba(train[cols].to_numpy())[:, 1])


def test_target_excludes_signal_to_fill_return():
    close, _ = example()
    target = forward_returns(close, horizon=2, lag=1)
    assert target.A.iloc[0] == pytest.approx(12 / 10 - 1)
    assert target.tail(3).isna().all().all()


def test_label_ends_use_trading_dates_and_purge_both_boundaries():
    # Irregular calendar with two holidays and exactly known endpoints.
    dates = pd.bdate_range("2022-10-01", "2025-02-28").delete([26, 72])
    rng = np.random.default_rng(42)
    close = pd.DataFrame(100 + rng.uniform(size=(len(dates), 5)), index=dates, columns=list("ABCDE"))
    dataset = build_dataset(close, close * 3)
    train, valid, test = split_by_time(dataset)
    for part, end in [(train, "2022-12-31"), (valid, "2024-12-31")]:
        allowed = dates[dates <= end]
        assert part.label_end.max() == allowed[-1]
        assert part.date.max() == allowed[-22]
        assert (part.label_end <= pd.Timestamp(end)).all()
    assert test.date.max() == dates[-1]
    assert test.loc[test.date == dates[-1], "fwd_ret"].isna().all()
    with pytest.raises(ValueError, match="label_end"):
        split_by_time(dataset.drop(columns="label_end"))


def test_history_warms_up_first_day_without_old_targets():
    close, scores = example()
    df = scores.assign(mom_21=scores.score, fwd_ret=1.0, label=2, label_end=scores.date)
    part = df[df.date >= close.index[3]]
    data = with_history(df, part, 3)
    assert data.loc[data.date < part.date.min(), ["fwd_ret", "label", "label_end"]].isna().all().all()
    _, _, meta = build_sequences(data, ["mom_21"], 3)
    assert meta.date.min() == part.date.min()
    assert len(meta) == len(part)


def test_ties_are_stable_disjoint_and_flat_without_signal():
    close = pd.DataFrame(columns=list("ABCDEFGHIJ"))
    df = pd.DataFrame({"ticker": close.columns, "score": [2] + [1] * 8 + [0], "date": 1})
    ordered = build_positions(df, close)
    pd.testing.assert_frame_equal(ordered, build_positions(df.iloc[::-1], close))
    assert not set(ordered.long[1]).intersection(ordered.short[1])
    flat = build_positions(df.assign(score=2), close)
    assert flat.long[1] == flat.short[1] == []


def test_next_close_fill_keeps_return_on_every_subsequent_fill_day():
    close, scores = example()
    ret, fills = run_backtest(scores, close, rebalance_days=1, cost_bps=0)
    # First price doubles before execution. Then the old book earns every close-to-close move.
    np.testing.assert_allclose(ret, [0, .5 / 10, .5 / 11, .5 / 12, .5 / 13])
    assert list(fills.index) == list(close.index[1:-1])
    assert list(fills.signal_date) == list(close.index[:-2])


def test_buy_hold_drifts_without_daily_rebalancing():
    close, scores = example()
    ret, fills = run_backtest(scores, close, rebalance_days=40, cost_bps=10)
    assert len(fills) == 1
    assert fills.turnover.iloc[0] == pytest.approx(1.0)
    np.testing.assert_allclose((1 + ret).cumprod(), [.999, 1.049, 1.099, 1.149, 1.199])


def test_switch_charges_both_legs_and_flat_prices_show_only_fees():
    close, scores = example()
    close[:] = 10
    scores.loc[scores.date >= close.index[2], "score"] *= -1
    ret, fills = run_backtest(scores, close, rebalance_days=2, cost_bps=10)
    np.testing.assert_allclose(fills.turnover, [1.0, 1.0 + 1.0 / .999])
    np.testing.assert_allclose(ret, [-.001, 0, -.001 * (1.0 + 1.0 / .999), 0, 0])


def test_offset_holds_cash_and_keeps_calendar():
    close, scores = example()
    ret, fills = run_backtest(scores, close, rebalance_days=3, cost_bps=0, offset=2)
    assert ret.index.equals(close.index[1:])
    assert fills.index[0] == close.index[3]
    assert ret.iloc[:3].eq(0).all()


def test_missing_scheduled_signal_or_price_is_reported():
    close, scores = example()
    with pytest.raises(ValueError, match="scheduled"):
        run_backtest(scores[scores.date != close.index[2]], close, rebalance_days=2)
    with pytest.raises(ValueError, match="price"):
        run_backtest(scores, close.mask(close == 11))


def test_drawdown_includes_starting_capital():
    assert performance_stats(pd.Series([-.1, .02]))["max_drawdown"] == pytest.approx(-.1)


def test_benchmark_uses_same_fill_and_entry_fee():
    close, _ = example()
    ret = buy_and_hold(close, close.index[1:], 10)
    np.testing.assert_allclose((1 + ret).cumprod(), [.999, 1.049, 1.099, 1.149, 1.199])
    with pytest.raises(ValueError, match="benchmark"):
        buy_and_hold(close.iloc[:-1], close.index[1:], 10)


def test_ic_drops_only_unavailable_targets():
    close, scores = example()
    row = rank_ic(scores, forward_returns(close, horizon=2, lag=1))
    assert row["ic_days"] == 3
    assert row["ic"] == pytest.approx(1)
