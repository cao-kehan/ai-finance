"""序列模型测试：确保序列构造无泄漏、NaN 已被正确过滤、接口与基线一致。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.sequence_models import SequenceRegressor, build_sequences  # noqa: E402

COLS = ["mom_21", "vol_21"]  # 真实因子前缀，feature_columns 才能识别


def make_frame(n_days: int = 60, n_tickers: int = 3, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    for tk in [f"T{i}" for i in range(n_tickers)]:
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "ticker": tk,
                    "mom_21": rng.normal(),
                    "vol_21": rng.normal(),
                    "fwd_ret": rng.normal(0, 0.01),
                }
            )
    return pd.DataFrame(rows)


def test_sequence_shapes() -> None:
    df = make_frame()
    X, y, meta = build_sequences(df, COLS, seq_len=10)
    assert X.ndim == 3
    assert X.shape[1] == 10 and X.shape[2] == len(COLS)
    assert len(X) == len(y) == len(meta)


def test_no_lookahead_in_window() -> None:
    """日期 i 的窗口含当日收盘信息，在 i+1 收盘成交。"""
    df = make_frame(n_days=30, n_tickers=1)
    seq_len = 5
    X, y, meta = build_sequences(df, COLS, seq_len=seq_len)
    # 第一个样本的窗口应等于第 0..4 行，标签等于第 4 行的 fwd_ret
    g = df.sort_values("date")
    np.testing.assert_allclose(X[0][:, 0], g["mom_21"].to_numpy()[:seq_len])
    assert np.isclose(y[0], g["fwd_ret"].to_numpy()[seq_len - 1])
    assert meta.date.iloc[0] == g.date.iloc[seq_len - 1]
    g.loc[seq_len:, COLS] = 1000
    changed, _, _ = build_sequences(g, COLS, seq_len)
    np.testing.assert_array_equal(changed[0], X[0])


def test_nan_windows_dropped() -> None:
    """窗口内出现 NaN 的样本必须被丢弃，否则训练会得到全 NaN。"""
    df = make_frame(n_days=40, n_tickers=1)
    df.loc[:5, "mom_21"] = np.nan
    X, y, _ = build_sequences(df, COLS, seq_len=10)
    assert np.isfinite(X).all(), "窗口不应含 NaN"
    assert np.isfinite(y).all()


def test_fit_predict_end_to_end() -> None:
    """小规模端到端训练，确认输出有限且列名正确。"""
    df = make_frame(n_days=80, n_tickers=4, seed=1)
    net = SequenceRegressor(cell="gru", seq_len=8)
    net.epochs = 2
    net.batch = 64
    net.fit(df)
    pred = net.predict_frame(df.drop(columns="fwd_ret"))
    assert pred.date.max() == df.date.max()
    assert len(pred) == 4 * (80 - 8 + 1)
    assert list(pred.columns) == ["date", "ticker", "score"]
    assert np.isfinite(pred["score"]).all()
    assert len(pred) > 0
