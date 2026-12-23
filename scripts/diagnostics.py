"""诊断脚本：IC 分析、成本敏感性、只做多/多空对比。

用法：python scripts/diagnostics.py
用于在正式报告之外，回答"为什么收益是正的/负的"这类问题。
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from ai_finance.backtest import performance_stats, run_backtest  # noqa: E402
from ai_finance.config import PROJECT_ROOT, data_dir, load_config  # noqa: E402
from ai_finance.data import pivot_close  # noqa: E402
from ai_finance.labels import split_by_time  # noqa: E402
from ai_finance.models import MODELS, predict_scores  # noqa: E402


def cross_sectional_ic(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """每个因子的日度截面秩相关（Spearman IC）。"""
    out = {}
    for c in cols:
        ic = df.groupby("date").apply(
            lambda g: g[c].corr(g["fwd_ret"], method="spearman"), include_groups=False
        )
        out[c] = ic.mean()
    return pd.Series(out).sort_values(ascending=False)


def with_temporary_backtest_param(key: str, value: str):
    """临时改写 config.yml 的一个字段（用于敏感性分析），退出时恢复。"""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        p = PROJECT_ROOT / "config.yml"
        orig = p.read_text(encoding="utf-8")
        try:
            p.write_text(orig.replace(key, value), encoding="utf-8")
            load_config.cache_clear()
            yield
        finally:
            p.write_text(orig, encoding="utf-8")
            load_config.cache_clear()

    return _ctx()


def main() -> None:
    import contextlib

    dataset = pd.read_parquet(data_dir("processed") / "dataset.parquet")
    prices = pd.read_parquet(data_dir("processed") / "prices_tidy.parquet")
    close = pivot_close(prices)
    train, _, test = split_by_time(dataset)

    model, cols = MODELS["linear"](train)
    scores = predict_scores(model, cols, test)
    merged = scores.merge(test[["date", "ticker", "fwd_ret"] + cols], on=["date", "ticker"])

    print("=== 单因子平均日 IC（测试集）===")
    print(cross_sectional_ic(merged, cols).round(4).to_string())

    print("\n=== 交易成本敏感性（linear 多空）===")
    for bps in [0, 1, 2, 5, 10]:
        with contextlib.ExitStack() as stack:
            stack.enter_context(with_temporary_backtest_param("cost_bps: 10", f"cost_bps: {bps}"))
            ret, _ = run_backtest(scores, close)
            st = performance_stats(ret)
        print(f"cost={bps:2d}bps  年化={st['annual_return']:+.2%}  Sharpe={st['sharpe']:+.2f}  回撤={st['max_drawdown']:.2%}")

    print("\n=== 只做多 vs 多空（cost=10bps）===")
    with contextlib.ExitStack() as stack:
        stack.enter_context(with_temporary_backtest_param("long_only: false", "long_only: true"))
        ret, _ = run_backtest(scores, close)
        st = performance_stats(ret)
    print(f"long_only  年化={st['annual_return']:+.2%}  Sharpe={st['sharpe']:+.2f}  回撤={st['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
