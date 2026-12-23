# AI Finance | Can sequence models improve stock rankings?

A Python study of 40 US stocks using adjusted daily prices and volume. I compare linear regression, logistic regression, a small MLP, an LSTM and a GRU on the same trading calendar.

**The first trading day matters.** With 40 sessions between trades, shifting the first signal by 0 to 39 sessions gave 40 overlapping schedules. The LSTM beat linear regression on net Sharpe in **7 of 40** schedules and the GRU in **17 of 40**. Both had lower median Sharpe than the linear model. These schedules share prices, so the counts measure sensitivity to timing. They cannot establish statistical significance.

![Sharpe ratios for all starting days](reports/start_dates.png)

[Full report in Chinese](reports/backtest_report.md) · [Sequence experiment](docs/sequence-models.md) · [All results and run details](reports/experiment_results.json)

## Reference run

The first signal uses the 2 January 2025 close. Trades fill at the following close. Results cover 493 daily observations through 21 December 2026. A 20-session prediction horizon and 40-session rebalance interval were inherited from the earlier project. They are different parameters.

| Model or portfolio | Annualized return | Sharpe | Max drawdown | Median Sharpe across starts |
|---|---:|---:|---:|---:|
| Linear regression | 9.98% | 0.64 | −20.07% | 0.54 |
| Logistic regression | 1.84% | 0.19 | −24.24% | 0.70 |
| MLP | 9.86% | 0.84 | −12.56% | 0.67 |
| LSTM | −4.50% | −0.32 | −18.55% | −0.16 |
| GRU | −6.90% | −0.54 | −25.12% | 0.39 |
| Equal-weight buy and hold | 15.90% | 0.89 | −19.70% | — |
| SPY buy and hold | 12.68% | 0.76 | −18.77% | — |

The five ranked portfolios buy eight stocks and short eight with equal initial dollar amounts on each side. Both buy-and-hold benchmarks are fully long. Their market exposures differ. All pay 10 basis points per dollar traded, including initial entry, with no forced sale on the last day. Annualization uses 252 sessions and a zero risk-free rate.

## Why did the original five-day model lose money?

The [first version](https://github.com/cao-kehan/ai-finance/commit/9c86b10bf0818ef0212cd8d3f5850ba218fbab51) reported a loss with a five-session target and five-session rebalancing. To test the cost explanation I kept those settings, corrected the event timing, and varied the one-way charge across 0, 1, 2, 5 and 10 basis points. I repeated the test for five rebalance intervals.

For linear regression the five-day schedule traded **33.38 times portfolio equity per year** at 10 bp. The modeled cost reduced annualized return by **3.72 percentage points**, and the corrected simulation remained positive. With a 40-day schedule the corresponding drag was **0.88 points**. The first loss did not reproduce. These comparisons isolate the modeled fee within each schedule. Changing the schedule also changes which stocks are held.

## Audit trail

- The logistic classifier now sorts by the probability of the top return tercile. Using binary predictions had tied many stocks. Ticker order resolves residual ties deterministically. A completely flat signal holds cash.
- Eight price and volume features are clipped at the 1st and 99th cross-sectional percentiles, then standardized each day. The old relative-strength column duplicated standardized 63-day momentum.
- A signal at close t uses data through t. The return target runs from close t+1 through t+1+h. Each training or validation label must end inside its own period. This removes 21 signal days at each boundary in the reference run.
- A 20-day sequence ends on the same signal date as the tabular input. Earlier features warm up each split. Inference needs no future returns. All five models must cover the same 19,760 stock-date pairs.
- Old holdings earn returns through each fill. Shares remain fixed between fills. Turnover uses absolute changes in portfolio weights after price drift, sized against pre-fee equity. Fees come out of cash.
- Training uses data through 2022 and recurrent early stopping uses 2023–24. The MLP uses an internal holdout within training and reached its 200-epoch cap with a convergence warning. One seed was used. The 2025–26 evaluation period was inspected in earlier versions. Treat all comparisons as exploratory.
- The fixed universe introduces survivorship bias. The model omits borrow fees, financing, market impact and slippage. Daily rank IC observations overlap. None of these backtests establishes live profitability.

## Reproduce

From the repository root, use a Python virtual environment with the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_pipeline.py
```

The first run obtains adjusted prices from Yahoo Finance through yfinance. Local Parquet files under `data/raw` and `data/processed` stay out of version control. The configured end date is exclusive. A new download can include vendor revisions. The results JSON records package versions, date ranges, a fingerprint of the stock price and volume panel, and model settings. Reference runs used Python 3.14 on CPU with one OpenBLAS thread and three PyTorch threads.

- `python scripts/run_pipeline.py --refresh` downloads prices again.
- `python scripts/sequence_experiment.py --quick` checks the recurrent path with one epoch per network and leaves the full reports untouched.
- `python scripts/diagnostics.py` prints factor rank ICs and compares long-only with long-short exposure at different costs without modifying configuration.

![Equity curves](reports/equity_curves.png)
