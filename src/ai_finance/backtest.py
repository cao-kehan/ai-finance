"""Close-to-close portfolio accounting with next-close execution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config
from .labels import EXECUTION_LAG


def build_positions(
    scores: pd.DataFrame, close: pd.DataFrame, *, long_only: bool | None = None
) -> pd.DataFrame:
    """Rank by score, then ticker. A constant signal holds cash."""
    cfg = load_config()["backtest"]
    if long_only is None:
        long_only = cfg["long_only"]
    if scores.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate score for date and ticker")
    if not scores.ticker.isin(close.columns).all():
        raise ValueError("Scored ticker missing from prices")
    positions = {}
    for date, group in scores.groupby("date"):
        s = group[np.isfinite(group.score)].sort_values(["score", "ticker"], ascending=[False, True])
        longs, shorts = [], []
        if s.score.nunique() > 1:
            n_long = max(1, int(len(s) * cfg["top_quantile"]))
            n_short = 0 if long_only else max(1, int(len(s) * cfg["bottom_quantile"]))
            if n_long + n_short > len(s):
                raise ValueError("Long and short portfolios would overlap")
            longs = s.ticker.head(n_long).tolist()
            shorts = s.ticker.tail(n_short).tolist()
        positions[date] = {"long": longs, "short": shorts}
    return pd.DataFrame.from_dict(positions, orient="index")


def run_backtest(
    scores: pd.DataFrame,
    close: pd.DataFrame,
    *,
    rebalance_days: int | None = None,
    cost_bps: float | None = None,
    offset: int = 0,
    long_only: bool | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Mark old shares through each fill. Trade at the next close and charge traded notional.

    Returns start one session after the first signal. No forced liquidation on the last day.
    Order sizes are fractions of pre-fee equity. Fees are paid from cash.
    """
    cfg = load_config()["backtest"]
    step = cfg["rebalance_days"] if rebalance_days is None else rebalance_days
    rate = (cfg["cost_bps"] if cost_bps is None else cost_bps) / 10_000
    if not 0 <= offset < step or not 0 <= rate < 1:
        raise ValueError("Invalid rebalance interval or trading cost")
    if not close.index.is_monotonic_increasing or close.index.has_duplicates or close.columns.has_duplicates:
        raise ValueError("Expected unique tickers and increasing price dates")
    if scores.empty:
        return pd.Series(dtype=float), pd.DataFrame()
    if not scores.date.isin(close.index).all():
        raise ValueError("Signal date missing from trading calendar")
    panel = close.loc[scores.date.min():]
    if not np.isfinite(panel.to_numpy()).all() or (panel <= 0).any().any():
        raise ValueError("Missing or invalid close price")
    dates = panel.index
    # A fill on the final close could never earn a return.
    signals = dates[offset : -(EXECUTION_LAG + 1) : step]
    targets = build_positions(scores[scores.date.isin(signals)], panel, long_only=long_only)
    if not signals.isin(targets.index).all():
        raise ValueError("Missing signal on a scheduled date")
    fills = dict(zip(dates[offset + EXECUTION_LAG : -1 : step], signals, strict=True))
    weights = np.zeros(len(panel.columns))
    records = []
    returns = []
    changes = panel.pct_change(fill_method=None).iloc[1:].to_numpy()
    for day, change in zip(dates[1:], changes):
        growth = 1.0 + weights @ change
        if growth <= 0:
            raise ValueError("Portfolio equity exhausted")
        # Fixed shares between trades. Their weights drift as prices change.
        weights *= (1.0 + change) / growth
        if day in fills:
            signal = fills[day]
            longs, shorts = targets.loc[signal, ["long", "short"]]
            target = np.zeros_like(weights)
            if longs:
                target[panel.columns.get_indexer(longs)] = (0.5 if shorts else 1.0) / len(longs)
            if shorts:
                target[panel.columns.get_indexer(shorts)] = -0.5 / len(shorts)
            turnover = float(np.abs(target - weights).sum())
            fee = rate * turnover
            if fee >= 1:
                raise ValueError("Fees exhaust portfolio equity")
            growth *= 1.0 - fee
            weights = target / (1.0 - fee)
            records.append(dict(date=day, signal_date=signal, long=longs, short=shorts,
                                turnover=turnover, cost=fee))
        returns.append(growth - 1.0)
    trades = pd.DataFrame(records).set_index("date") if records else pd.DataFrame()
    return pd.Series(returns, index=dates[1:], dtype=float), trades


def performance_stats(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    """常用绩效指标。"""
    if returns.empty:
        return {"annual_return": np.nan, "sharpe": np.nan, "max_drawdown": np.nan,
                "total_return": np.nan, "volatility": np.nan, "n_days": 0}

    equity = (1.0 + returns).cumprod()
    total = float(equity.iloc[-1] - 1.0)
    ann = float(equity.iloc[-1] ** (periods_per_year / len(returns)) - 1.0)
    vol = float(returns.std() * np.sqrt(periods_per_year))
    sharpe = float(returns.mean() / returns.std() * np.sqrt(periods_per_year)) if returns.std() > 0 else np.nan
    peak = equity.cummax().clip(lower=1.0)
    dd = float((equity / peak - 1.0).min())

    return {
        "annual_return": ann,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "total_return": total,
        "volatility": vol,
        "n_days": int(len(returns)),
    }
