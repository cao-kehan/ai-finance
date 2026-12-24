# AI Finance | Does more factor history improve stock rankings?

This study compares daily rankings of 40 US stocks. It uses eight price and volume factors, a 20-session return target and a common test window spanning 2025–26.

**The original trading calendar gave a misleading impression of model rankings.** With 40 sessions between trades, linear regression led logistic regression on net Sharpe at the original start (0.641 vs. 0.192). Moving the first signal three sessions later reversed that ranking (0.920 vs. 0.972). Logistic regression led in 32 of 40 starts. Each start uses much of the same price history, so these counts describe timing sensitivity.

[Full report in Chinese](reports/backtest_report.md) · [Study design](docs/sequence-models.md) · [Hands-on replay](docs/replay.md) · [Raw metrics](reports/experiment_results.json)

## Three checks on the result

**Input history.** A paired Ridge comparison isolates the change in inputs. Both regressions use the same 68,880 labeled training rows, the same regularization coefficient and the same 19,760 test predictions. Today's eight factors already use rolling price and volume data. Adding their previous 19 snapshots increased the feature count to 160. Mean daily rank IC fell from **0.0375 to −0.0091**. The wider model had a higher net Sharpe in 3 of 20 starts at 20-session rebalancing and 18 of 40 at 40-session rebalancing.

**Training seeds.** An LSTM trained with seed 42 never exceeded the linear baseline on net Sharpe across the 20 starts of a 20-session cycle. With seeds 43 and 44 it did so 12 times and once. The result is sensitive to initialization and training order. All seeds are shown below.

![Paired differences in Sharpe by seed, start and rebalance interval](reports/seed_comparison.png)

**Trading frequency.** The 20-session holding schedule matches the return target. The original 40-session schedule tests less frequent trading. Every pair of models uses the same starting day, calendar, fees and final valuation date. The table counts strict wins on net Sharpe.

| Model | Comparator | Every 20 sessions | Every 40 sessions |
|---|---|---:|---:|
| Logistic regression | Linear regression | 18/20 | 32/40 |
| MLP | Linear regression | 13/20 | 26/40 |
| LSTM, seeds 42 / 43 / 44 | Linear regression | 0 / 12 / 1 of 20 | 7 / 19 / 18 of 40 |
| GRU, seeds 42 / 43 / 44 | Linear regression | 5 / 4 / 5 of 20 | 17 / 21 / 12 of 40 |
| Ridge, 20 snapshots | Ridge, one snapshot | 3/20 | 18/40 |

The recurrent models showed no consistent advantage in these comparisons. This is a retrospective experiment on a fixed stock list and a previously inspected test window. The results do not establish which model would perform best in new market conditions.

## Reference run

This table reports the five original models at offset zero, with seed 42 for the neural networks. The first signal uses the 2 January 2025 close. Trades fill at the following close. Results cover 493 daily observations through 21 December 2026. A 20-session prediction horizon and 40-session rebalance interval were inherited from the earlier project. They are different parameters.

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

The [first version](https://github.com/cao-kehan/ai-finance/commit/9c86b10bf0818ef0212cd8d3f5850ba218fbab51) reported a loss with a five-session target and five-session rebalancing. The corrected backtest keeps those settings and varies the one-way fee across 0, 1, 2, 5 and 10 basis points. The sensitivity table covers five rebalance intervals.

For linear regression the five-day schedule traded **33.38 times portfolio equity per year** at 10 bp. The modeled cost reduced annualized return by **3.72 percentage points**. With a 40-day schedule the corresponding drag was **0.88 points**. The corrected run remained positive at 10 bp (13.59% before costs and 9.88% after costs). These comparisons isolate the modeled fee within each schedule. Changing the schedule also changes which stocks are held.

## Audit trail

- The logistic classifier now sorts by the probability of the top return tercile. Using binary predictions had tied many stocks. Ticker order resolves residual ties deterministically. A completely flat signal holds cash.
- Eight price and volume features are clipped at the 1st and 99th cross-sectional percentiles, then standardized each day. The old relative-strength column duplicated standardized 63-day momentum.
- A signal at close t uses data through t. The return target runs from close t+1 through t+1+h. Each training or validation label must end inside its own period. This removes 21 signal days at each boundary in the reference run.
- A 20-day sequence ends on the same signal date as the tabular input. Earlier features warm up each split. Inference needs no future returns. All five models must cover the same 19,760 stock-date pairs.
- Old holdings earn returns through each fill. Shares remain fixed between fills. Turnover uses absolute changes in portfolio weights after price drift, sized against pre-fee equity. Fees come out of cash.
- Training uses data through 2022 and recurrent early stopping uses 2023–24. The MLP uses an internal holdout within training and reached its 200-epoch cap with a convergence warning. The table uses seed 42. Sensitivity checks also use seeds 43 and 44 for LSTM and GRU. The 2025–26 evaluation period was inspected in earlier versions. Treat all comparisons as exploratory.
- The fixed universe introduces survivorship bias. The model omits borrow fees, financing, market impact and slippage. Daily rank IC observations overlap. None of these backtests establishes live profitability.

## Reproduce

From the repository root, use a Python virtual environment with the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_pipeline.py
```

The first run obtains adjusted prices from Yahoo Finance through yfinance. Local Parquet files under `data/raw` and `data/processed` stay out of version control. The configured end date is exclusive. A new download can include vendor revisions. The results JSON records package versions, date ranges, a fingerprint of the stock price and volume panel, and model settings. Reference runs used Python 3.14 on CPU with one OpenBLAS thread and three PyTorch threads.

- `python scripts/replay.py --interval 40 --offset 3` refits two models from local data and prints results without changing reports.
- `python scripts/run_pipeline.py --refresh` downloads prices again.
- `python scripts/sequence_experiment.py --quick` checks the recurrent path with one epoch per network and leaves the full reports untouched.
- `python scripts/diagnostics.py` prints factor rank ICs and compares long-only with long-short exposure at different costs without modifying configuration.

![Equity curves](reports/equity_curves.png)
