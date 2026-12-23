"""因子计算：全部基于宽表（index=日期, columns=股票代码）。

所有因子都遵循同一约定：
- **只用当日及以前的数据**（避免前视偏差）
- 返回带 MultiIndex 列 (factor_name, ticker) 的 DataFrame
- 截面上做标准化由 labels / 模型层统一处理，因子层只负责"原值"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


def _wrap(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """给宽表套上 (factor_name, ticker) 的 MultiIndex 列。"""
    out = frame.copy()
    out.columns = pd.MultiIndex.from_product([[name], out.columns])
    return out


def momentum(close: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """动量因子：过去 N 个交易日的收益率（每列一个窗口）。"""
    cfg = load_config()
    windows = windows or cfg["factors"]["momentum_windows"]
    return pd.concat(
        [_wrap(close.pct_change(w, fill_method=None), f"mom_{w}") for w in windows], axis=1
    )


def reversal(close: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """短期反转：1 日收益取原值，5 日收益取负（多因子文献的常见方向）。"""
    cfg = load_config()
    windows = windows or cfg["factors"]["reversal_windows"]
    parts = []
    for w in windows:
        r = close.pct_change(w, fill_method=None)
        if w >= 5:
            r = -r
        parts.append(_wrap(r, f"rev_{w}"))
    return pd.concat(parts, axis=1)


def volatility(close: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
    """历史波动率：日收益率的滚动标准差，年化。"""
    cfg = load_config()
    window = window or int(cfg["factors"]["volatility_window"])
    ret = close.pct_change(fill_method=None)
    vol = ret.rolling(window, min_periods=window).std() * np.sqrt(252)
    return _wrap(vol, f"vol_{window}")


def volume_anomaly(volume: pd.DataFrame, window: int | None = None) -> pd.DataFrame:
    """成交量异动：当日成交量 / 过去 N 日均量 - 1。"""
    cfg = load_config()
    window = window or int(cfg["factors"]["volume_window"])
    avg = volume.rolling(window, min_periods=window).mean()
    ratio = volume / avg.replace(0, np.nan)
    return _wrap(ratio - 1, f"volratio_{window}")


def relative_strength(close: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """相对强弱：个股收益减去当日截面中位数（近似相对市场的超额收益）。"""
    ret = close.pct_change(window, fill_method=None)
    market = ret.median(axis=1)
    rs = ret.sub(market, axis=0)
    return _wrap(rs, f"rs_{window}")


def build_factors(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """批量计算全部因子，返回长表：date, ticker, factor_name, value。"""
    wide = pd.concat(
        [
            momentum(close),
            reversal(close),
            volatility(close),
            volume_anomaly(volume),
            # rs_63 equals mom_63 after cross-sectional centering.
        ],
        axis=1,
    )

    factor_names = wide.columns.get_level_values(0).unique().tolist()
    parts = []
    for name in factor_names:
        block = wide[name]  # DataFrame(index=date, columns=ticker)
        tidy = block.stack(future_stack=True).rename("value").reset_index()
        tidy.columns = ["date", "ticker", "value"]
        tidy["factor_name"] = name
        parts.append(tidy)
    long = pd.concat(parts, ignore_index=True)

    # 去极值：按 (date, factor) 做 1%/99% winsorize，避免极端值主导标准化
    values = long.groupby(["date", "factor_name"])["value"]
    long["value"] = long["value"].clip(
        values.transform("quantile", q=0.01), values.transform("quantile", q=0.99)
    )
    return long.dropna(subset=["value"]).reset_index(drop=True)
