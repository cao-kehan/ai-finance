"""标签与特征矩阵：把因子长表转成"每个 (日期, 股票) 一行"的训练表。

核心防泄漏约定
- 特征：t 日收盘后可得的因子
- 标签：t 日收盘后到 t+h 日收盘的收益，t+h 日收盘时才可知
- 训练/验证/测试严格按时间切分，任何标准化统计量只从训练集学习
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config


def forward_returns(close: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """未来 h 日收益（宽表）。

    用 `shift(-h)` 保证 t 行的标签只用到 t+h 的信息；
    最后 h 行没有标签，自然为 NaN。
    """
    cfg = load_config()
    horizon = horizon or int(cfg["labels"]["horizon"])
    return close.shift(-horizon) / close - 1.0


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


def build_dataset(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """构建训练表：每行 = 一个 (日期, 股票)。

    列：date, ticker, 各因子列, fwd_ret, label
    """
    from .factors import build_factors

    cfg = load_config()
    horizon = int(cfg["labels"]["horizon"])
    fwd = forward_returns(close, horizon)
    label = cross_sectional_rank(fwd)

    factors_long = build_factors(close, volume)
    wide = factors_long.pivot_table(
        index=["date", "ticker"], columns="factor_name", values="value"
    )

    # 截面标准化：每个日期内部做 z-score（只用当日截面，不跨时间泄漏统计量）
    wide = wide.groupby(level="date").transform(
        lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0.0
    )

    fwd_long = fwd.stack(future_stack=True).rename("fwd_ret").reset_index()
    fwd_long.columns = ["date", "ticker", "fwd_ret"]
    label_long = label.stack(future_stack=True).rename("label").reset_index()
    label_long.columns = ["date", "ticker", "label"]

    merged = (
        wide.reset_index()
        .merge(fwd_long, on=["date", "ticker"], how="inner")
        .merge(label_long, on=["date", "ticker"], how="left")
    )
    return merged.sort_values(["date", "ticker"]).reset_index(drop=True)


def split_by_time(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按配置的时间切分训练/验证/测试集。"""
    cfg = load_config()
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    valid_end = pd.Timestamp(cfg["split"]["valid_end"])

    train = dataset[dataset["date"] <= train_end]
    valid = dataset[(dataset["date"] > train_end) & (dataset["date"] <= valid_end)]
    test = dataset[dataset["date"] > valid_end]
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)
