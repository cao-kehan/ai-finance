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
    if series.empty:
        raise ValueError("No complete, nonconstant cross-sections to score")
    # Daily ICs overlap. This is a descriptive ratio, with no annualization.
    sd = float(series.std(ddof=1)) if len(series) > 1 else None
    ratio = float(series.mean() / sd) if sd is not None and sd > 1e-12 else None
    return dict(ic=float(series.mean()), ic_hit_rate=float((series > 0).mean()),
                ic_days=len(series), ic_std=sd, icir=ratio)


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
    if step <= 0:
        raise ValueError("Rebalance interval must be positive")
    values = []
    for offset in range(step):
        ret, _ = run_backtest(scores, close, offset=offset, rebalance_days=step)
        stats = performance_stats(ret)
        if offset == 0:
            anchor = stats
        values.append(stats["sharpe"])
    return dict(first_start=anchor, min=float(min(values)), median=float(np.median(values)),
                max=float(max(values)), sharpe_by_offset=values)


def paired_sharpe(candidate, reference):
    """Compare like-for-like starts, including exact ties in the denominator."""
    a, b = np.asarray(candidate, dtype=float), np.asarray(reference, dtype=float)
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Expected matched, nonempty offset series")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Undefined Sharpe in offset comparison")
    delta = a - b
    return {"wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
            "count": len(a), "median_delta": float(np.median(delta))}


def compare_schedules(signals, close, intervals):
    """Run each model for every start. Keep one row per model and interval."""
    comparisons = {}
    for step in sorted(set(intervals)):
        rows = {name: timing_sensitivity(s, close, step) for name, s in signals.items()}
        for name, row in rows.items():
            ref = "ridge_today" if name.startswith("ridge_") else "linear"
            row["reference"] = ref
            row["paired"] = paired_sharpe(row["sharpe_by_offset"], rows[ref]["sharpe_by_offset"])
        comparisons[str(step)] = rows
    return comparisons


def evaluate(panel, close, volume, *, quick=False):
    cfg = load_config()
    params = cfg["backtest"]
    horizon = int(cfg["labels"]["horizon"])
    step = int(params["rebalance_days"])
    truth = forward_returns(close, horizon=horizon, lag=EXECUTION_LAG)
    signals = {
        name: panel[["date", "ticker", name]].rename(columns={name: "score"})
        for name in panel.columns if name not in ("date", "ticker")
    }
    models, curves = {}, {}
    diagnostics = {name: rank_ic(s, truth) for name, s in signals.items()}
    for name in ("linear", "logistic", "mlp", "lstm", "gru"):
        if quick and name == "mlp":
            continue
        ret, trades = run_backtest(signals[name], close)
        if curves and not ret.index.equals(next(iter(curves.values())).index):
            raise ValueError("Inconsistent evaluation calendars")
        curves[name] = ret
        models[name] = dict(**performance_stats(ret), **diagnostics[name],
                            fills=len(trades), first_fill=str(trades.index[0].date()),
                            last_return=str(ret.index[-1].date()))
    if quick:
        return {"models": models}, curves

    # Compare horizon-matched trading with the previous reference interval.
    # The same predictions, calendars and transaction assumptions apply to both.
    schedules = compare_schedules(signals, close, (horizon, step))
    offsets = {}
    for name in models:
        row = schedules[str(step)][name]
        offsets[name] = {k: row[k] for k in ("min", "median", "max", "sharpe_by_offset")}
        offsets[name]["higher_than_linear"] = row["paired"]["wins"]
        offsets[name]["median_delta_to_linear"] = row["paired"]["median_delta"]

    dates = next(iter(curves.values())).index
    benchmark = cfg["universe"]["benchmark"]
    spy = pd.read_parquet(data_dir("raw") / f"{benchmark}.parquet").set_index("date")[["close"]]
    baselines = {}
    for label, prices in (("Equal weight", close), (benchmark, spy)):
        ret = buy_and_hold(prices, dates, params["cost_bps"])
        baselines[label] = performance_stats(ret)
        curves[label] = ret

    results = dict(
        settings=dict(**params, horizon=horizon, lag=EXECUTION_LAG),
        models=models, benchmarks=baselines, timing_sensitivity=offsets,
        robustness={"schedules": schedules, "signal_stats": diagnostics},
        logistic_cost_sweep=cost_sweep(signals["logistic"], close),
        five_day_controls=five_day_controls(close, volume),
    )
    return results, curves
