"""下载数据脚本：python scripts/download_data.py [--force]"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# 允许直接 python scripts/xxx.py 运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_finance.config import data_dir, load_config  # noqa: E402
from ai_finance.data import clean_prices, download_prices, load_universe  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="忽略缓存重新下载")
    args = parser.parse_args()

    cfg = load_config()
    tickers = load_universe()
    logging.info("股票池 %d 只：%s ...", len(tickers), ", ".join(tickers[:8]))

    tidy = download_prices(tickers, force=args.force)
    cleaned = clean_prices(tidy)
    if set(cleaned["ticker"]) != set(tickers):
        raise ValueError("Incomplete universe. Existing processed file left unchanged.")
    download_prices([cfg["universe"]["benchmark"]], start=cfg["split"]["valid_end"],
                    force=args.force)

    out = data_dir("processed") / "prices_tidy.parquet"
    cleaned.to_parquet(out, index=False)
    logging.info("已保存 %s：%d 行，%d 只股票", out, len(cleaned), cleaned["ticker"].nunique())
    logging.info("日期范围：%s ~ %s", cleaned["date"].min().date(), cleaned["date"].max().date())
    logging.info("基准：%s", cfg["universe"]["benchmark"])


if __name__ == "__main__":
    main()
