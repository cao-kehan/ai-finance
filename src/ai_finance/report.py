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


def plot_seed_comparison(results):
    """Plot each paired Sharpe difference, grouped by the trained network and seed."""
    import numpy as np
    from matplotlib.lines import Line2D

    schedules = results["robustness"]["schedules"]
    training = results["run"]["training"]
    keys = sorted(k for k in training if k.startswith(("lstm", "gru")))
    keys.sort(key=lambda k: (not k.startswith("lstm"), training[k]["seed"]))
    labels = [f"{k.split('_')[0].upper()}  ·  {training[k]['seed']}" for k in keys]
    count = len(schedules)
    fig, grid = plt.subplots(1, count, figsize=(6.1 * count, 3.2 + .47 * len(keys)),
                             squeeze=False, sharex=True, sharey=True)
    ink, sea, amber = "#17354C", "#02766A", "#AD4B25"
    fig.subplots_adjust(left=.15, right=.92, top=.74, bottom=.22, wspace=.26)
    fig.text(.05, .91, "LSTM and GRU vs. linear regression", fontsize=18,
             fontweight="bold", color=ink)
    fig.text(.05, .845, "Change in net Sharpe for the same starting day. Positive values favor the network.",
             fontsize=10.5, color=ink)
    for col, (step, rows) in enumerate(schedules.items()):
        ax = grid[0, col]
        ax.set_title(f"Trade every {step} sessions", loc="left", fontsize=11, color=ink, weight="bold")
        ax.axvline(0, color=ink, lw=1.1, alpha=.7)
        ax.text(1.03, 1.03, "Wins", transform=ax.transAxes, fontsize=10, color=ink, weight="bold")
        base = np.array(rows["linear"]["sharpe_by_offset"])
        for i, key in enumerate(keys):
            row = rows[key]
            delta = np.asarray(row["sharpe_by_offset"]) - base
            y = i + np.linspace(-.20, .20, len(delta))
            ax.scatter(delta, y, c="#829CAF", alpha=.67, s=22, linewidths=0)
            median = row["paired"]["median_delta"]
            color = sea if median >= 0 else amber
            ax.scatter([median], [i], marker="D", s=67, color=color, edgecolors="white", zorder=3)
            ax.text(1.03, i, f"{row['paired']['wins']}/{step}", color=ink, va="center",
                    transform=ax.get_yaxis_transform(), fontsize=10)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .45, -.55)
        ax.axhline(len(labels) / 2 - .5, color="#D1DDE6", lw=.9)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E5ECF0")
        for edge in ax.spines.values():
            edge.set_visible(False)
    handles = [
        Line2D([], [], marker=mark, color=color, linewidth=0, markersize=7, label=name)
        for mark, color, name in (("o", "#829CAF", "One start date"),
                                  ("D", amber, "Negative median"), ("D", sea, "Positive median"))
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.04, .063), ncol=3, frameon=False)
    fig.text(.05, .041, "Rows show training seeds. Start dates share market data and are not independent trials.",
             color="#486075", fontsize=9)
    fig.savefig(reports_dir() / "seed_comparison.png", dpi=int(load_config()["output"]["dpi"]),
                bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def robustness_tables(results):
    """Render the paired controls using exactly the numbers shown in the JSON."""
    checks = results["robustness"]
    history = results["run"]["history_control"]
    training = results["run"]["training"]
    specs = [("linear", "Linear"), ("logistic", "Logistic"), ("mlp", "MLP")]
    for cell in ("lstm", "gru"):
        specs += [(k, f"{cell.upper()} · {v['seed']}") for k, v in training.items() if k.startswith(cell)]
    specs += [("ridge_today", "Ridge · 当天"), ("ridge_history", "Ridge · 历史窗口")]
    steps = list(checks["schedules"])
    headings = ["模型 · 随机种子", "平均秩 IC", "ICIR"]
    for step in steps:
        headings.extend([f"{step} 日胜出", f"{step} 日夏普差中位数"])
    lines = [
        "## 调仓间隔、随机种子与历史窗口",
        "",
        f"所有模型预测未来 {results['settings']['horizon']} 个交易日的收益。"
        "调仓间隔决定多久交易一次。比较时只改变交易日程，同一模型沿用相同的预测分数。",
        "",
        f"两组岭回归使用相同的 {history['train_rows']:,} 条训练样本和 {history['test_rows']:,} 条测试记录，"
        f"采用相同的惩罚系数（{history['alpha']:g}）。当天组使用 {history['today_width']} 个特征，"
        f"历史组将连续 {history['lookback']} 日的因子按时间顺序展开为 {history['history_width']} 个特征。"
        "当天因子本身也包含滚动历史信息。",
        "",
        "在同一起点和调仓间隔下，分别计算模型与基线的扣费后夏普比率之差。"
        "历史窗口组与当天岭回归相比，其余模型与线性回归相比。正差计为一次胜出。"
        "ICIR 为日度秩 IC 的均值除以样本标准差，未年化。",
        "",
        "| " + " | ".join(headings) + " |",
        "|---|" + "---:|" * (len(headings) - 1),
    ]
    for key, label in specs:
        signal = checks["signal_stats"][key]
        ratio = signal["icir"]
        cells = [label, f"{signal['ic']:+.4f}", "—" if ratio is None else f"{ratio:+.3f}"]
        for step in steps:
            row = checks["schedules"][step][key]
            stats = row["paired"]
            if row["reference"] == key:
                cells.extend(["基线", "—"])
            else:
                cells.extend([f"{stats['wins']}/{stats['count']}", f"{stats['median_delta']:+.3f}"])
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, "", "![Paired Sharpe by training seed](seed_comparison.png)", ""]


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
    plot_seed_comparison(results)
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
        *robustness_tables(results),
        "## 解读边界",
        "",
        "- 各起点共享大量行情，只用于检查结果是否依赖调仓日。不能将它们当作独立样本计算显著性。",
        "- 股票池固定，存在幸存者偏差。成交假设未计借券费、滑点、融资费用或市场冲击。",
        "- 这段历史数据在早期版本中已被查看。所有敏感性结果均属探索性分析，不能证明参数最优。",
        "- 不同随机种子只反映同一数据上重新训练的差异。主表只展示原始种子。训练轮数、样本日期与完整结果见 experiment_results.json。",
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
