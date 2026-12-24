"""Fit two models locally and change one execution assumption. No downloads or file writes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.backtest import performance_stats, run_backtest
from ai_finance.config import load_config
from ai_finance.experiment import load_panel
from ai_finance.labels import build_dataset, split_by_time
from ai_finance.models import fit_linear_baseline, fit_logistic, predict_scores


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=cfg["backtest"]["rebalance_days"])
    parser.add_argument("--cost-bps", type=float, default=cfg["backtest"]["cost_bps"])
    parser.add_argument("--offset", type=int, default=0, help="First signal, counting from zero")
    args = parser.parse_args()
    if not 0 <= args.offset < args.interval or not 0 <= args.cost_bps < 10000:
        parser.error("Use 0 <= offset < interval and 0 <= cost-bps < 10000")

    close, volume = load_panel()
    train, _, test = split_by_time(build_dataset(close, volume))
    if args.interval >= test.date.nunique() - 1:
        parser.error("Not enough test sessions to compare all starting days")
    print(f"Forecast {cfg['labels']['horizon']} days | rebalance {args.interval} days | "
          f"one-way fee {args.cost_bps:g} bp | selected offset {args.offset}")
    table = {}
    for name, fit in (("linear", fit_linear_baseline), ("logistic", fit_logistic)):
        # Fit once per model. The same scores are used at every offset.
        model, cols = fit(train)
        scores = predict_scores(model, cols, test[["date", "ticker", *cols]])
        sharpes = []
        for offset in range(args.interval):
            returns, fills = run_backtest(scores, close, rebalance_days=args.interval,
                                          cost_bps=args.cost_bps, offset=offset)
            stats = performance_stats(returns)
            sharpes.append(stats["sharpe"])
            if offset == args.offset:
                print(f"{name:9s}  first fill {fills.index[0].date()}  fills {len(fills):2d}  "
                      f"CAGR {stats['annual_return']:+.2%}  Sharpe {stats['sharpe']:+.3f}  "
                      f"max drawdown {stats['max_drawdown']:.2%}")
        table[name] = np.asarray(sharpes)
    # Subtract at matched starts before taking the median.
    gap = table["logistic"] - table["linear"]
    if not np.isfinite(gap).all():
        raise ValueError("An offset has undefined Sharpe. Check the price series.")
    print(f"Logistic beat linear on net Sharpe for {(gap > 0).sum()}/{len(gap)} starts. "
          f"Median paired gap {np.median(gap):+.3f}.")


if __name__ == "__main__":
    main()
