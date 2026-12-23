"""Paired experiments. Each model sees the same sessions and tradable universe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import performance_stats, run_backtest
from .config import data_dir, load_config
from .labels import EXECUTION_LAG, build_dataset, forward_returns, split_by_time
from .models import fit_linear_baseline, fit_logistic, predict_scores


def rank_ic(scores, truth):
    """Daily cross-sectional Spearman correlation. Last unobserved targets are excluded."""
    wide = scores.pivot(index="date", columns="ticker", values="score")
    actual = truth.reindex_like(wide).dropna(how="any")
    series = wide.loc[actual.index].rank(axis=1).corrwith(actual.rank(axis=1), axis=1).dropna()
    return dict(ic=float(series.mean()), ic_hit_rate=float((series > 0).mean()), ic_days=len(series))


def buy_and_hold(prices, return_dates, bps):
    """Equal initial dollars per ticker at the first fill, then hold fixed shares."""
    panel = prices.reindex(return_dates)
    if panel.empty or not np.isfinite(panel.to_numpy()).all() or (panel <= 0).any().any():
        raise ValueError("Incomplete benchmark on the strategy calendar")
    nav = panel.div(panel.iloc[0]).mean(axis=1) - bps / 10_000
    return nav / nav.shift(1, fill_value=1.0) - 1.0


def cost_sweep(scores, close):
    rows = []
    for step in (5, 10, 20, 40, 60):
        for cost in (0, 1, 2, 5, 10):
            ret, trades = run_backtest(scores, close, rebalance_days=step, cost_bps=cost)
            rows.append(dict(rebalance_days=step, cost_bps=cost,
                             annual_traded_notional=float(trades.turnover.sum() * 252 / len(ret)),
                             **performance_stats(ret)))
    return rows


def five_day_controls(close, volume):
    """Retest the original five-session target with the same corrected execution rules."""
    train, _, test = split_by_time(build_dataset(close, volume, horizon=5))
    controls = {}
    for name, fit in (("linear", fit_linear_baseline), ("logistic", fit_logistic)):
        model, cols = fit(train)
        controls[name] = cost_sweep(predict_scores(model, cols, test), close)
    return controls


def timing_sensitivity(scores, close, step):
    """Vary the starting session only. Cash before first trade, identical end date."""
    values = []
    for offset in range(step):
        ret, _ = run_backtest(scores, close, offset=offset, rebalance_days=step)
        values.append(performance_stats(ret)["sharpe"])
    return dict(min=float(min(values)), median=float(np.median(values)),
                max=float(max(values)), sharpe_by_offset=values)


def evaluate(panel, close, volume, *, quick=False):
    cfg = load_config()
    params = cfg["backtest"]
    truth = forward_returns(close, lag=EXECUTION_LAG)
    models, curves, offsets = {}, {}, {}
    signals = {}
    for name in panel.columns[2:]:
        scores = panel[["date", "ticker", name]].rename(columns={name: "score"})
        signals[name] = scores
        ret, trades = run_backtest(scores, close)
        if curves and not ret.index.equals(next(iter(curves.values())).index):
            raise ValueError("Inconsistent evaluation calendars")
        curves[name] = ret
        models[name] = dict(**performance_stats(ret), **rank_ic(scores, truth),
                            fills=len(trades), first_fill=str(trades.index[0].date()),
                            last_return=str(ret.index[-1].date()))
        if not quick:
            offsets[name] = timing_sensitivity(scores, close, params["rebalance_days"])
    if quick:
        return {"models": models}, curves

    linear = np.array(offsets["linear"]["sharpe_by_offset"])
    for row in offsets.values():
        delta = np.array(row["sharpe_by_offset"]) - linear
        row["higher_than_linear"] = int((delta > 0).sum())
        row["median_delta_to_linear"] = float(np.median(delta))
    dates = next(iter(curves.values())).index
    benchmark = cfg["universe"]["benchmark"]
    spy = pd.read_parquet(data_dir("raw") / f"{benchmark}.parquet").set_index("date")[["close"]]
    baselines = {}
    for label, prices in (("Equal weight", close), (benchmark, spy)):
        ret = buy_and_hold(prices, dates, params["cost_bps"])
        baselines[label] = performance_stats(ret)
        curves[label] = ret

    results = dict(
        settings=dict(**params, horizon=cfg["labels"]["horizon"], lag=EXECUTION_LAG),
        models=models, benchmarks=baselines, timing_sensitivity=offsets,
        logistic_cost_sweep=cost_sweep(signals["logistic"], close),
        five_day_controls=five_day_controls(close, volume),
    )
    return results, curves
