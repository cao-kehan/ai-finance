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
    ax.legend(ncol=3, fontsize=9)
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
        dd = equity / equity.cummax().clip(lower=1.0) - 1.0
        ax.plot(dd.index, dd.values, linewidth=1.0, label=name)
    ax.set_title("Drawdown (test period)")
    ax.set_ylabel("Drawdown")
    ax.legend(ncol=3, fontsize=9)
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


def plot_timing(timing, step):
    """Show every start date; one dot per schedule and diamonds for medians."""
    fig, ax = plt.subplots(figsize=(9, 4.1))
    labels = {"linear": "Linear", "logistic": "Logistic", "mlp": "MLP",
              "lstm": "LSTM", "gru": "GRU"}
    for i, (name, row) in enumerate(timing.items()):
        values = row["sharpe_by_offset"]
        y = [i + 0.42 * (j / max(1, step - 1) - 0.5) for j in range(step)]
        ax.scatter(values, y, s=22, alpha=.62, c="#16847E", edgecolors="none",
                   label="One starting day" if not i else None)
        ax.scatter(row["median"], i, marker="D", s=58, c="#153650", edgecolors="white",
                   label="Median" if not i else None, zorder=3)
    ax.axvline(0, linewidth=.9, color="#7B8C99")
    ax.set_yticks(range(len(labels)), [labels[k] for k in timing])
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.22)
    ax.set_xlabel("Annualized Sharpe ratio after costs")
    ax.set_title(f"How much does the first trade matter?  |  {step} starting days", loc="left", pad=15)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    fig.tight_layout()
    fig.savefig(reports_dir() / "start_dates.png", dpi=int(load_config()["output"]["dpi"]))
    plt.close(fig)


def write_reports(results, curves):
    """Export all summaries and figures together, from this run only."""
    import json

    directory = reports_dir()
    meta = results["run"]
    settings = results["settings"]
    models = results["models"]
    step = settings["rebalance_days"]
    first = models["linear"]
    baselines = results["benchmarks"]
    timing = results["timing_sensitivity"]

    def save(name, value):
        text = json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False)
        (directory / name).write_text(text + "\n", encoding="utf-8", newline="\n")

    save("experiment_results.json", results)
    save("sequence_experiment.json", {"models": models, "training": meta["training"],
                                      "timing_sensitivity": timing})
    save("benchmark_comparison.json", {"models": models, "benchmarks": baselines})
    plot_timing(timing, step)
    plot_equity_curves(curves)
    plot_drawdowns(curves)
    plot_feature_importance(pd.Series(meta["linear_weights"]))

    lines = [
        "# 多因子选股实验",
        "",
        f"共 {meta['tickers']} 只股票、{len(meta['features'])} 个因子。预测未来 {settings['horizon']} 个交易日的收益。"
        f"首次成交 {first['first_fill']}，末次估值 {first['last_return']}，共 {first['n_days']} 个日收益。",
        "",
        f"主实验每 {step} 个交易日调仓，共 {first['fills']} 次。"
        f"按成交金额收取单边 {settings['cost_bps']} bp。年化按 252 个交易日计算，夏普比率假设无风险收益为零。",
        "",
        "## 同期比较",
        "",
        "| 模型或基准 | 年化收益 | 夏普比率 | 最大回撤 | 年化波动率 | 平均秩 IC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in {**models, **baselines}.items():
        ic = f"{row['ic']:+.4f}" if "ic" in row else "—"
        lines.append(f"| {name} | {row['annual_return']:+.2%} | {row['sharpe']:.2f} | "
                     f"{row['max_drawdown']:.2%} | {row['volatility']:.2%} | {ic} |")
    lines += [
        "",
        f"日度秩 IC 衡量模型分数与未来收益的截面 Spearman 相关性。"
        f"仅 {first['ic_days']} 个信号日有完整标签。预测和回测仍保留样本末段。",
        "",
        "基准在首次成交日等额买入并持有，承担同样的建仓费。基准为纯多头，风险敞口与多空组合不同。",
        "",
        "## 亏损是否可以归因于成本",
        "",
        "原版曾出现五日调仓亏损。下表用修正后的成交与持仓规则重做对照。每行只改费率，"
        "成本影响为两种费率的年化收益之差。成交额计入买入和卖出，按净资产的倍数年化。",
        "",
        "| 模型 | 预测期 | 调仓间隔 | 零成本年化 | 10 bp 年化 | 成本影响（百分点） | 年化成交额（10 bp） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    experiments = [(k, 5, v) for k, v in results["five_day_controls"].items()]
    experiments.append(("logistic", settings["horizon"], results["logistic_cost_sweep"]))
    for name, horizon, sweep in experiments:
        pairs = {(r["rebalance_days"], r["cost_bps"]): r for r in sweep}
        for days in sorted({k[0] for k in pairs}):
            gross = pairs[days, 0]["annual_return"]
            net = pairs[days, 10]["annual_return"]
            amount = pairs[days, 10]["annual_traded_notional"]
            lines.append(f"| {name} | {horizon} | {days} | {gross:+.2%} | {net:+.2%} | "
                         f"{100 * (gross - net):.2f} | {amount:.2f}× |")
    lines += [
        "",
        "## 首次调仓日期对结果的影响",
        "",
        f"将首次发出信号的日期依次推迟 0 到 {step - 1} 个交易日，等待期持有现金。"
        "每组都使用同一段行情、同一组模型和同一估值终点。逐组与同日起步的线性回归比较。",
        "",
        "| 模型 | 最低夏普 | 中位夏普 | 最高夏普 | 夏普超过线性回归的次数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in timing.items():
        count = "—" if name == "linear" else f"{row['higher_than_linear']}/{step}"
        lines.append(f"| {name} | {row['min']:.2f} | {row['median']:.2f} | {row['max']:.2f} | {count} |")
    lines += [
        "",
        "![Sharpe by starting day](start_dates.png)",
        "",
        "## 解读边界",
        "",
        "- 各起点共享大量行情，只用于检查结果是否依赖调仓日。不能将它们当作独立样本计算显著性。",
        "- 股票池固定，存在幸存者偏差。成交假设未计借券费、滑点、融资费用或市场冲击。",
        "- 这段历史数据在早期版本中已被查看。所有敏感性结果均属探索性分析，不能证明参数最优。",
        "- 神经网络仅使用一个随机种子。训练轮数、样本日期和各次结果见 experiment_results.json。",
        (f"- MLP 运行了 {meta['training']['mlp']['epochs_run']} 轮，"
         f"训练上限为 {meta['training']['mlp']['max_epochs']} 轮。达到上限不能视为已收敛。"),
        "",
        "![Equity curves](equity_curves.png)",
        "",
        "![Drawdown](drawdowns.png)",
    ]
    (directory / "backtest_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log = [f"seed={meta['seed']}  features={len(meta['features'])}  train_complete={meta['train_complete_rows']}"]
    for name, row in models.items():
        info = meta["training"].get(name, {})
        log.append(f"{name:10s}  Sharpe={row['sharpe']:+.4f}  IC={row['ic']:+.4f}  "
                   f"days={row['n_days']}  epochs={info.get('epochs_run', '-')}")
    (directory / "sequence_run.log").write_text("\n".join(log) + "\n", encoding="utf-8", newline="\n")
