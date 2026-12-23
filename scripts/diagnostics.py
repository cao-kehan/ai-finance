"""Standalone factor and portfolio diagnostics without mutating config.yml."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.backtest import performance_stats, run_backtest
from ai_finance.evaluation import rank_ic
from ai_finance.experiment import load_panel
from ai_finance.labels import build_dataset, split_by_time
from ai_finance.models import fit_linear_baseline, predict_scores


def main():
    close, volume = load_panel()
    train, _, test = split_by_time(build_dataset(close, volume))
    model, cols = fit_linear_baseline(train)
    scores = predict_scores(model, cols, test)
    truth = test.pivot(index="date", columns="ticker", values="fwd_ret")
    print("Mean daily rank IC")
    for col in cols:
        stats = rank_ic(test[["date", "ticker", col]].rename(columns={col: "score"}), truth)
        print(f"{col:14s} {stats['ic']:+.4f}")
    print("Linear regression cost and exposure comparison")
    for long_only in (False, True):
        for bps in (0, 1, 2, 5, 10):
            ret, _ = run_backtest(scores, close, cost_bps=bps, long_only=long_only)
            row = performance_stats(ret)
            print(f"{long_only=}  {bps:2d} bps  CAGR={row['annual_return']:+.2%}  "
                  f"Sharpe={row['sharpe']:+.2f}  maxDD={row['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
