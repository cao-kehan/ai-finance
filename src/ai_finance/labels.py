"""标签与特征矩阵：把因子长表转成"每个 (日期, 股票) 一行"的训练表。

核心防泄漏约定
- 特征：t 日收盘后可得的因子
- 标签：t+1 日收盘到 t+1+h 日收盘的收益，在 label_end 才可知
- 训练/验证/测试严格按时间切分，任何标准化统计量只从训练集学习
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


EXECUTION_LAG = 1  # Signals after close, execution at the next session's close.


def forward_returns(
    close: pd.DataFrame, horizon: int | None = None, *, lag: int = 0
) -> pd.DataFrame:
    """未来 h 日收益（宽表）。

    lag 是信号到成交的交易日数。最后 lag+h 行自然为 NaN。
    """
    cfg = load_config()
    horizon = int(cfg["labels"]["horizon"]) if horizon is None else horizon
    if horizon <= 0 or lag < 0:
        raise ValueError("Invalid horizon or execution lag")
    return close.shift(-(lag + horizon)) / close.shift(-lag) - 1.0


def cross_sectional_rank(fwd: pd.DataFrame, n_classes: int | None = None) -> pd.DataFrame:
    """把未来收益按截面分位切成 n_classes 组，返回 0..n-1 的类别。"""
    cfg = load_config()
    n_classes = n_classes or int(cfg["labels"]["n_classes"])

    def _bin(row: pd.Series) -> pd.Series:
        valid = row.dropna()
        if len(valid) < n_classes:
            return pd.Series(np.nan, index=row.index)
        # qcut 用 rank 保证组内数量均衡
        labels = pd.qcut(valid.rank(method="first"), n_classes, labels=False)
        return labels.reindex(row.index)

    return fwd.apply(_bin, axis=1)


def build_dataset(
    close: pd.DataFrame, volume: pd.DataFrame, *, horizon: int | None = None
) -> pd.DataFrame:
    """构建训练表：每行 = 一个 (日期, 股票)。

    列：date, ticker, 各因子列, fwd_ret, label, label_end
    """
    from .factors import build_factors

    cfg = load_config()
    horizon = int(cfg["labels"]["horizon"]) if horizon is None else horizon
    if not close.index.is_monotonic_increasing or close.index.has_duplicates:
        raise ValueError("Expected strictly increasing trading dates")
    fwd = forward_returns(close, horizon, lag=EXECUTION_LAG)
    label = cross_sectional_rank(fwd)

    factors_long = build_factors(close, volume)
    wide = factors_long.pivot_table(
        index=["date", "ticker"], columns="factor_name", values="value"
    )

    # 截面标准化：每个日期内部做 z-score（只用当日截面，不跨时间泄漏统计量）
    by_day = wide.groupby(level="date")
    sd = by_day.transform("std", ddof=0)
    wide = (wide - by_day.transform("mean")) / sd.mask(sd == 0, 1.0)

    fwd_long = fwd.stack(future_stack=True).rename("fwd_ret").reset_index()
    fwd_long.columns = ["date", "ticker", "fwd_ret"]
    label_long = label.stack(future_stack=True).rename("label").reset_index()
    label_long.columns = ["date", "ticker", "label"]

    merged = (
        wide.reset_index()
        .merge(fwd_long, on=["date", "ticker"], how="inner")
        .merge(label_long, on=["date", "ticker"], how="left")
    )
    end_dates = close.index.to_series().shift(-(horizon + EXECUTION_LAG))
    merged["label_end"] = merged["date"].map(end_dates)
    return merged.sort_values(["date", "ticker"]).reset_index(drop=True)


def split_by_time(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按配置的时间切分训练/验证/测试集。"""
    cfg = load_config()
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    valid_end = pd.Timestamp(cfg["split"]["valid_end"])

    if "label_end" not in dataset:
        raise ValueError("Missing label_end: rebuild the dataset from prices")
    # Use the actual target end date. No holdout price enters training or early stopping.
    train = dataset[(dataset["date"] <= train_end) & (dataset["label_end"] <= train_end)]
    valid = dataset[(dataset["date"] > train_end) & (dataset["date"] <= valid_end)
                    & (dataset["label_end"] <= valid_end)]
    test = dataset[dataset["date"] > valid_end]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
