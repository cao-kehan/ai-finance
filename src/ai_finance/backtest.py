"""回测层：把预测分数转成组合收益，并计算绩效指标。

刻意做得"朴素"且诚实：
- 每 `rebalance_days` 个交易日调仓一次
- 组合等权持有 top / bottom 分位
- 扣除单边交易成本 `cost_bps`
- 不做杠杆、不做卖空借券费（在报告中说明）

避免的坑
- 标签是未来 h 日收益，所以调仓间隔应与 h 对齐，否则标签会重叠
- 交易成本忽略不计是最常见的"回测虚高"来源
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


def build_positions(scores: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """根据分数构建调仓日的多空持仓。

    Returns
    -------
    DataFrame(index=调仓日期, columns=[long, short])，每格是 ticker 列表
    """
    cfg = load_config()["backtest"]
    q = float(cfg["top_quantile"])
    long_only = bool(cfg["long_only"])

    positions = {}
    for date, group in scores.groupby("date"):
        s = group.set_index("ticker")["score"].dropna()
        if len(s) < 10:
            continue
        n = max(1, int(len(s) * q))
        longs = s.nlargest(n).index.tolist()
        shorts = [] if long_only else s.nsmallest(n).index.tolist()
        positions[date] = {"long": longs, "short": shorts}

    return pd.DataFrame.from_dict(positions, orient="index")


def run_backtest(
    scores: pd.DataFrame,
    close: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    """执行回测。

    Returns
    -------
    daily_returns: 组合的日收益序列
    positions: 调仓记录（含实际使用的调仓日）
    """
    cfg = load_config()["backtest"]
    rebalance = int(cfg["rebalance_days"])
    cost = float(cfg["cost_bps"]) / 10_000.0

    all_pos = build_positions(scores, close)
    if all_pos.empty:
        return pd.Series(dtype=float), all_pos

    dates = close.index.sort_values()
    pos_dates = [d for d in all_pos.index if d in dates]
    if len(pos_dates) < 2:
        return pd.Series(dtype=float), all_pos

    # 调仓日按固定间隔抽样
    rebal_dates = pos_dates[::rebalance]
    daily = close.pct_change(fill_method=None).fillna(0.0)

    rets: list[float] = []
    idx: list[pd.Timestamp] = []
    prev_long: set[str] = set()
    prev_short: set[str] = set()

    for i, d in enumerate(rebal_dates):
        end = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else dates[-1]
        window_dates = dates[(dates > d) & (dates <= end)]
        if len(window_dates) == 0:
            continue

        longs = all_pos.loc[d, "long"]
        shorts = all_pos.loc[d, "short"]

        # 交易成本：调仓时换手部分按单边成本计
        turnover_long = len(set(longs) - prev_long) + len(prev_long - set(longs))
        turnover_short = len(set(shorts) - prev_short) + len(prev_short - set(shorts))
        n_names = max(1, len(longs) + len(shorts))
        cost_ratio = cost * (turnover_long + turnover_short) / n_names

        period = daily.loc[window_dates, longs + shorts].copy()
        # 单只股票的日收益里含有"调仓当天"的收益，这里从下一个交易日起算
        if len(period) > 0:
            period.iloc[0] = 0.0

        long_ret = period[longs].mean(axis=1) if longs else pd.Series(0.0, index=period.index)
        if shorts:
            short_ret = -period[shorts].mean(axis=1)
        else:
            short_ret = pd.Series(0.0, index=period.index)

        combo = (long_ret + short_ret) / (2.0 if shorts else 1.0)
        combo.iloc[0] -= cost_ratio

        rets.extend(combo.tolist())
        idx.extend(combo.index.tolist())
        prev_long, prev_short = set(longs), set(shorts)

    series = pd.Series(rets, index=pd.DatetimeIndex(idx)).sort_index()
    return series, all_pos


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
    peak = equity.cummax()
    dd = float((equity / peak - 1.0).min())

    return {
        "annual_return": ann,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "total_return": total,
        "volatility": vol,
        "n_days": int(len(returns)),
    }
