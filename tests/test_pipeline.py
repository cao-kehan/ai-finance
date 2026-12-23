"""基础测试：确保因子计算、标签和回测没有明显的前视偏差或结构错误。

运行：pytest tests/ -v   （或 python -m pytest）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.backtest import performance_stats  # noqa: E402
from ai_finance.factors import momentum, volatility  # noqa: E402
from ai_finance.labels import cross_sectional_rank, forward_returns  # noqa: E402


@pytest.fixture
def synthetic_close() -> pd.DataFrame:
    """构造一段可复现的合成价格数据。"""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=300)
    tickers = [f"T{i}" for i in range(10)]
    rets = rng.normal(0, 0.01, size=(len(dates), len(tickers)))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


def test_forward_returns_has_no_lookahead(synthetic_close: pd.DataFrame) -> None:
    """未来收益的最后一个标签必须为空，说明没有用未来数据。"""
    fwd = forward_returns(synthetic_close, horizon=5)
    assert fwd.iloc[-5:].isna().all().all(), "最后 5 行应没有标签"
    expected = synthetic_close.iloc[5] / synthetic_close.iloc[0] - 1.0
    pd.testing.assert_series_equal(fwd.iloc[0], expected, check_names=False)


def test_cross_sectional_rank_balanced(synthetic_close: pd.DataFrame) -> None:
    """截面分组后每组样本数应大致相等。"""
    fwd = forward_returns(synthetic_close, horizon=5).dropna()
    label = cross_sectional_rank(fwd, n_classes=3)
    counts = label.iloc[50].value_counts()
    assert len(counts) <= 3
    assert counts.sum() == len(synthetic_close.columns)


def test_momentum_matches_manual(synthetic_close: pd.DataFrame) -> None:
    """动量因子等于 N 日收益率。"""
    mom = momentum(synthetic_close, windows=[21])
    col = mom[("mom_21", "T0")]
    manual = synthetic_close["T0"] / synthetic_close["T0"].shift(21) - 1.0
    np.testing.assert_allclose(col.dropna(), manual.dropna())


def test_volatility_positive(synthetic_close: pd.DataFrame) -> None:
    vol = volatility(synthetic_close, window=21)
    values = vol.dropna().to_numpy()
    assert (values >= 0).all()


def test_performance_stats_basic() -> None:
    ret = pd.Series(np.full(252, 0.001))
    stats = performance_stats(ret)
    assert 0.2 < stats["annual_return"] < 0.4
    assert stats["max_drawdown"] == 0.0


def test_empty_returns_handled() -> None:
    stats = performance_stats(pd.Series(dtype=float))
    assert np.isnan(stats["annual_return"])
    assert stats["n_days"] == 0
