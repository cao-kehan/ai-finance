"""报告层：把回测结果画成图、生成 Markdown 报告。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面环境也能出图
import matplotlib.pyplot as plt
import pandas as pd

from .config import load_config, reports_dir


def plot_equity_curves(
    curves: dict[str, pd.Series], filename: str = "equity_curves.png"
) -> Path:
    """多模型净值曲线对比。"""
    cfg = load_config()
    path = reports_dir() / filename
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, ret in curves.items():
        if ret is None or ret.empty:
            continue
        equity = (1.0 + ret).cumprod()
        ax.plot(equity.index, equity.values, label=name, linewidth=1.2)
    ax.set_title("Cumulative Equity (test period)")
    ax.set_ylabel("Equity (1.0 = start)")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=int(cfg["output"]["dpi"]))
    plt.close(fig)
    return path


def plot_drawdowns(curves: dict[str, pd.Series], filename: str = "drawdowns.png") -> Path:
    """回撤曲线。"""
    cfg = load_config()
    path = reports_dir() / filename
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, ret in curves.items():
        if ret is None or ret.empty:
            continue
        equity = (1.0 + ret).cumprod()
        dd = equity / equity.cummax() - 1.0
        ax.fill_between(dd.index, dd.values, 0, alpha=0.3, label=name)
    ax.set_title("Drawdown (test period)")
    ax.set_ylabel("Drawdown")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=int(cfg["output"]["dpi"]))
    plt.close(fig)
    return path


def plot_feature_importance(
    coefs: pd.Series, filename: str = "linear_weights.png"
) -> Path:
    """线性模型的因子权重，作为可解释性检查。"""
    cfg = load_config()
    path = reports_dir() / filename
    fig, ax = plt.subplots(figsize=(8, 4))
    coefs.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Linear model standardised coefficients")
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    fig.savefig(path, dpi=int(cfg["output"]["dpi"]))
    plt.close(fig)
    return path


def write_markdown_report(
    stats: dict[str, dict[str, float]],
    extra_notes: list[str] | None = None,
    filename: str = "backtest_report.md",
) -> Path:
    """生成可提交到仓库的 Markdown 回测报告。"""
    path = reports_dir() / filename
    lines = ["# 回测报告", ""]

    lines.append("## 指标对比（测试集）")
    lines.append("")
    lines.append("| 模型 | 年化收益 | Sharpe | 最大回撤 | 波动率 | 交易日数 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, s in stats.items():
        lines.append(
            "| {n} | {a:.2%} | {sh:.2f} | {dd:.2%} | {v:.2%} | {d} |".format(
                n=name,
                a=s.get("annual_return", float("nan")),
                sh=s.get("sharpe", float("nan")),
                dd=s.get("max_drawdown", float("nan")),
                v=s.get("volatility", float("nan")),
                d=s.get("n_days", 0),
            )
        )
    lines.append("")

    if extra_notes:
        lines.append("## 说明")
        lines.append("")
        for note in extra_notes:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("## 已知局限")
    lines.append("")
    lines.append("- 使用当前股票池回看历史，存在幸存者偏差，收益被系统性高估。")
    lines.append("- 回测不含滑点、卖空借券费和冲击成本，只计固定单边费率。")
    lines.append("- 未做多重检验校正；只报告一套固定参数的结果。")
    lines.append("")
    lines.append("> 仅用于学习研究，不构成投资建议。")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
