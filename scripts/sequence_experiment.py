"""项目 A：时序深度学习 vs 线性基线。

核心问题：把 CV 论文里的深度学习经验迁移到金融序列上，能不能带来增量？

严谨性要求
- 所有模型用**完全相同**的数据、时间切分、回测参数
- 序列模型用验证集做早停，测试集完全不参与任何选择
- 同时报告 IC（信号质量）和回测指标（扣成本后的实际收益）

用法：python scripts/sequence_experiment.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from ai_finance.backtest import performance_stats, run_backtest
from ai_finance.config import PROJECT_ROOT, data_dir, reports_dir
from ai_finance.data import pivot_close
from ai_finance.labels import split_by_time
from ai_finance.models import MODELS, predict_scores
from ai_finance.sequence_models import SequenceRegressor


def cross_sectional_ic(scores: pd.DataFrame, truth: pd.DataFrame) -> tuple[float, float]:
    """返回 (平均日秩相关 IC, IC>0 的交易日占比)。"""
    m = scores.merge(truth[["date", "ticker", "fwd_ret"]], on=["date", "ticker"], how="inner")
    if m.empty:
        return float("nan"), float("nan")
    ic = m.groupby("date").apply(
        lambda g: g["score"].corr(g["fwd_ret"], method="spearman")
        if len(g) >= 5 else np.nan,
        include_groups=False,
    ).dropna()
    if ic.empty:
        return float("nan"), float("nan")
    return float(ic.mean()), float((ic > 0).mean())


def evaluate(name: str, scores: pd.DataFrame, close: pd.DataFrame, truth: pd.DataFrame) -> dict:
    ic, hit = cross_sectional_ic(scores, truth)
    ret, _ = run_backtest(scores, close)
    st = performance_stats(ret)
    return {
        "model": name,
        "ic": round(ic, 4),
        "ic_hit_rate": round(hit, 4),
        "annual_return": round(st["annual_return"], 4),
        "sharpe": round(st["sharpe"], 3),
        "max_drawdown": round(st["max_drawdown"], 4),
        "n_days": st["n_days"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑测试集，减少训练轮数")
    args = ap.parse_args()

    dataset = pd.read_parquet(data_dir("processed") / "dataset.parquet")
    prices = pd.read_parquet(data_dir("processed") / "prices_tidy.parquet")
    close = pivot_close(prices)
    train, valid, test = split_by_time(dataset)

    print(f"数据：train {len(train)}, valid {len(valid)}, test {len(test)}")
    print("=" * 78)

    results: list[dict] = []

    # ---------- 1. 线性/MLP 基线（和主流水线一致） ----------
    for name in ["linear", "logistic", "mlp"]:
        model, cols = MODELS[name](train)
        scores = predict_scores(model, cols, test)
        row = evaluate(name, scores, close, test)
        results.append(row)
        print(f"{name:<12} IC={row['ic']:+.4f}  年化={row['annual_return']:+.2%}  "
              f"Sharpe={row['sharpe']:+.2f}  回撤={row['max_drawdown']:.2%}")

    # ---------- 2. 序列模型 ----------
    for cell in ["lstm", "gru"]:
        print(f"\n训练 {cell.upper()} ……", flush=True)
        seq = SequenceRegressor(cell=cell)
        if args.quick:
            seq.epochs = 10
        seq.fit(train, valid_df=valid)
        scores = seq.predict_frame(test)
        row = evaluate(cell, scores, close, test)
        results.append(row)
        print(f"{cell:<12} IC={row['ic']:+.4f}  年化={row['annual_return']:+.2%}  "
              f"Sharpe={row['sharpe']:+.2f}  回撤={row['max_drawdown']:.2%}")
        print(f"  训练轮数 {seq.train_info_['epochs_run']}，最佳验证损失 {seq.train_info_['best_val_loss']:.6f}")

    # ---------- 3. 输出 ----------
    print("=" * 78)
    df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
    print(df.to_string(index=False))

    out = reports_dir() / "sequence_experiment.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n结果已保存：{out}")

    # 结论
    best_base = max(r["sharpe"] for r in results if r["model"] in {"linear", "logistic", "mlp"})
    best_seq = max((r["sharpe"] for r in results if r["model"] in {"lstm", "gru"}), default=float("-inf"))
    verdict = (
        "序列模型有增量" if best_seq > best_base + 0.05
        else "序列模型没有明显增量（与基线持平或更差）"
    )
    print(f"\n结论：{verdict}（最佳基线 Sharpe={best_base:.2f}，最佳序列 Sharpe={best_seq:.2f}）")


if __name__ == "__main__":
    main()
