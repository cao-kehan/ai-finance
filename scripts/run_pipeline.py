"""Rebuild targets, fit every model and regenerate all tracked results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.config import data_dir, load_config
from ai_finance.data import clean_prices, download_prices, load_universe
from ai_finance.evaluation import evaluate
from ai_finance.experiment import fit_models, load_panel
from ai_finance.report import write_reports


def prepare_prices(refresh):
    cfg = load_config()
    path = data_dir("processed") / "prices_tidy.parquet"
    if refresh or not path.exists():
        tidy = clean_prices(download_prices(force=refresh))
        if set(tidy.ticker) != set(load_universe()):
            raise ValueError("Incomplete price download")
        tidy.to_parquet(path, index=False)
    benchmark = cfg["universe"]["benchmark"]
    if refresh or not (data_dir("raw") / f"{benchmark}.parquet").exists():
        download_prices([benchmark], start=cfg["split"]["valid_end"], force=refresh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Download fresh adjusted prices")
    parser.add_argument("--quick", action="store_true", help="Smoke test only, without exporting reports")
    args = parser.parse_args()
    prepare_prices(args.refresh)
    close, volume = load_panel()
    panel, details = fit_models(close, volume, quick=args.quick)
    results, curves = evaluate(panel, close, volume, quick=args.quick)
    for name, row in results["models"].items():
        print(f"{name:10s}  N={row['n_days']}  IC={row['ic']:+.4f}  "
              f"CAGR={row['annual_return']:+.2%}  Sharpe={row['sharpe']:+.3f}", flush=True)
    if args.quick:
        print("Smoke test only. No reports written.")
        return
    results["run"] = details
    write_reports(results, curves)
    print("Reports updated.")


if __name__ == "__main__":
    main()
