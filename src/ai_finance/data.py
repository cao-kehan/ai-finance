"""数据层：从 Yahoo Finance 拉取日线数据，清洗并落盘。

设计要点
- 下载与清洗分离：`download_prices` 只负责取数并缓存原始数据，`clean_prices` 负责质量检查。
- 结果以 parquet 存储，读取比反复网络请求快得多。
- 行情缺失时由实验入口检查价格和成交量矩阵是否完整。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .config import data_dir, load_config

log = logging.getLogger(__name__)

# 长表（tidy）列名，后续所有模块都基于这个结构
TIDY_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "volume"]


def load_universe(path: str | Path | None = None) -> list[str]:
    """读取股票池文件（每行一个代码）。"""
    cfg = load_config()
    p = Path(path) if path else Path(cfg["_project_root"]) / cfg["universe"]["tickers_file"]
    if not p.exists():
        raise FileNotFoundError(f"股票池文件不存在：{p}")
    tickers = [
        line.strip().upper()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not tickers:
        raise ValueError("股票池为空")
    return tickers


def download_prices(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """下载日线数据，返回长表并按 ticker 缓存到 parquet。

    参数
    ----
    tickers: 股票池；默认从 config 读取
    start/end: 日期范围；默认从 config 读取
    force: 为 True 时忽略缓存重新下载
    """
    # 延迟导入：没网或没装 yfinance 时，其他模块仍可单独使用
    import yfinance as yf

    cfg = load_config()
    tickers = tickers or load_universe()
    start = start or cfg["data"]["start"]
    end = end or cfg["data"]["end"]

    raw_dir = data_dir("raw")
    frames: list[pd.DataFrame] = []
    missing: list[str] = []

    for ticker in tickers:
        cache = raw_dir / f"{ticker}.parquet"
        if cache.exists() and not force:
            df = pd.read_parquet(cache)
            log.info("缓存命中 %s (%d 行)", ticker, len(df))
        else:
            try:
                hist = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    interval=cfg["data"]["frequency"],
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
            except Exception as exc:  # 网络错误不应中断整个下载
                log.warning("下载 %s 失败：%s", ticker, exc)
                missing.append(ticker)
                continue

            if hist is None or hist.empty:
                log.warning("%s 返回空数据", ticker)
                missing.append(ticker)
                continue

            # yfinance 新版本返回 MultiIndex 列，压平成单层
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)

            df = hist.reset_index().rename(
                columns={
                    "Date": "date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df.to_parquet(cache, index=False)
            log.info("已下载 %s (%d 行)", ticker, len(df))

        df = df.copy()
        df["ticker"] = ticker
        frames.append(df)

    if missing:
        log.warning("以下代码下载失败：%s", ", ".join(missing))
    if not frames:
        raise RuntimeError("没有任何行情数据，请检查网络或股票池")

    tidy = pd.concat(frames, ignore_index=True)
    tidy = tidy[tidy["date"].between(start, end, inclusive="left")]
    tidy = tidy[[c for c in TIDY_COLUMNS if c in tidy.columns]]
    tidy["date"] = pd.to_datetime(tidy["date"])
    return tidy.sort_values(["ticker", "date"]).reset_index(drop=True)


def clean_prices(tidy: pd.DataFrame) -> pd.DataFrame:
    """质量检查与清洗。

    规则：
    1. 丢弃 close 为空或 <= 0 的行
    2. 在保留的记录中按 ticker 前向填充缺失的其他字段
    3. 剔除有效交易日少于 `data.min_bars` 的股票
    """
    cfg = load_config()
    min_bars = int(cfg["data"]["min_bars"])

    df = tidy.copy()
    df = df[df["close"].notna() & (df["close"] > 0)]
    df = df.sort_values(["ticker", "date"])

    price_cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df[price_cols] = df.groupby("ticker", group_keys=False)[price_cols].ffill()

    counts = df.groupby("ticker")["close"].count()
    keep = counts[counts >= min_bars].index
    dropped = sorted(set(counts.index) - set(keep))
    if dropped:
        log.info("剔除历史过短的股票 %d 只：%s", len(dropped), ", ".join(dropped[:10]))
    return df[df["ticker"].isin(keep)].reset_index(drop=True)


def pivot_close(tidy: pd.DataFrame) -> pd.DataFrame:
    """将长表转换为宽表（index=date, columns=ticker），供因子计算使用。"""
    return tidy.pivot(index="date", columns="ticker", values="close").sort_index()
