"""完整流水线：数据 → 因子 → 模型 → 回测 → 报告。

python scripts/run_pipeline.py            # 用已保存的数据
python scripts/run_pipeline.py --refresh  # 重新下载数据
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from ai_finance.backtest import performance_stats, run_backtest  # noqa: E402
from ai_finance.config import data_dir, load_config  # noqa: E402
from ai_finance.data import clean_prices, download_prices, pivot_close  # noqa: E402
from ai_finance.labels import build_dataset, split_by_time  # noqa: E402
from ai_finance.models import MODELS, predict_scores  # noqa: E402
from ai_finance.report import (  # noqa: E402
    plot_drawdowns,
    plot_equity_curves,
    plot_feature_importance,
    write_markdown_report,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_or_download(refresh: bool) -> pd.DataFrame:
    path = data_dir("processed") / "prices_tidy.parquet"
    if path.exists() and not refresh:
        log.info("读取本地数据 %s", path)
        return pd.read_parquet(path)

    log.info("下载行情数据……")
    tidy = download_prices(force=refresh)
    cleaned = clean_prices(tidy)
    cleaned.to_parquet(path, index=False)
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="重新下载数据")
    args = parser.parse_args()

    cfg = load_config()
    prices = load_or_download(args.refresh)

    close = pivot_close(prices)
    volume = prices.pivot(index="date", columns="ticker", values="volume").sort_index()
    log.info("宽表：%d 个交易日 × %d 只股票", len(close), close.shape[1])

    dataset = build_dataset(close, volume)
    dataset.to_parquet(data_dir("processed") / "dataset.parquet", index=False)
    log.info("数据集：%d 行，%d 列", len(dataset), dataset.shape[1])

    train, valid, test = split_by_time(dataset)
    log.info("切分：train=%d, valid=%d, test=%d", len(train), len(valid), len(test))
    if len(test) == 0:
        raise SystemExit("测试集为空，请检查 config.yml 的时间切分")

    curves: dict[str, pd.Series] = {}
    stats: dict[str, dict[str, float]] = {}

    for name, fit_fn in MODELS.items():
        log.info("训练模型 %s……", name)
        model, cols = fit_fn(train)
        scores = predict_scores(model, cols, test)
        if scores.empty:
            log.warning("%s 没有可用预测", name)
            continue
        returns, _ = run_backtest(scores, close)
        curves[name] = returns
        stats[name] = performance_stats(returns)
        log.info("%s 指标：%s", name, stats[name])

    if not curves:
        raise SystemExit("所有模型都没有产出回测结果")

    plot_equity_curves(curves)
    plot_drawdowns(curves)

    # 线性模型权重（可解释性）
    linear_model, linear_cols = MODELS["linear"](train)
    coefs = pd.Series(
        linear_model.named_steps["reg"].coef_, index=linear_cols, name="coef"
    )
    plot_feature_importance(coefs)

    report_path = write_markdown_report(
        stats,
        extra_notes=[
            f"训练期截止 {cfg['split']['train_end']}，验证期截止 {cfg['split']['valid_end']}，测试期从其后开始。",
            f"调仓间隔 {cfg['backtest']['rebalance_days']} 日，单边成本 {cfg['backtest']['cost_bps']} bps。",
            "线性模型权重图见 `reports/linear_weights.png`，可直接读成「哪个因子在起作用」。",
        ],
    )
    log.info("报告已生成：%s", report_path)


if __name__ == "__main__":
    main()
