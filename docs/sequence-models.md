# What changes when the model gets more history?

The first experiment changed both the model and its inputs. To separate those choices, this study includes a paired linear comparison and a separate check on the stability of two neural networks.

## 1. Hold the model fixed

Signals are available after close t. The return target runs from close t+1 to close t+21. Both Ridge models use ordinary squared error and an L2 penalty of 1 in scikit-learn. The penalty was held fixed across the two input sizes. No tuning was performed on the test data.

| | Latest snapshot | Full window |
|---|---:|---:|
| Factor dates | t | t−19 through t |
| Predictors | 8 | 160 |
| Complete training windows | 68,880 | 68,880 |
| Test stock-date pairs | 19,760 | 19,760 |
| Mean daily rank IC | 0.0375 | −0.0091 |
| Daily ICIR | 0.120 | −0.030 |

Both arms use the same complete windows. The short arm selects only the final row after building windows, so it cannot gain extra training dates. The long arm flattens the window in chronological order. Each model scales its columns using its own training data. A single snapshot already includes trailing price and volume statistics, including 252-day momentum.

The wider inputs did not improve mean daily rank IC. The larger parameter count and fixed penalty may affect the comparison. The result applies to this specification. See [fit_history_control](../src/ai_finance/experiment.py).

## 2. Repeat training

LSTM and GRU each use 20 sessions of eight factors. A single 32-unit recurrent layer feeds a prediction head with dropout. Adam minimizes mean squared error. The lowest validation loss determines the checkpoint, with five epochs of patience. Seeds 42, 43 and 44 change initialization and minibatch shuffling. The reference table keeps seed 42 even when another seed looks better.

![Changes in net Sharpe relative to linear regression](../reports/seed_comparison.png)

The original 40-session schedule had only 13 fills. For a schedule of length k, the experiment delays the first signal by each offset from 0 to k−1. Cash earns zero until the first fill. Holding shares fixed between fills lets weights drift. All runs use the same final close. A win means the model's net Sharpe exceeds its comparator at the same offset. Median differences are computed after pairing.

These are overlapping schedules. Their counts cannot be interpreted as the number of independent trials, a success probability or a significance test.

## 3. Check what each statistic measures

- **Rank IC** is the daily cross-sectional Spearman correlation between scores and forward returns. The mean uses 473 dates with complete forward labels.
- **ICIR** divides that mean by the sample standard deviation of daily IC, without annualization. Adjacent forward returns overlap. Undefined ratios are reported as null.
- **Portfolio Sharpe** uses all 493 close-to-close observations, a zero risk-free rate and 252 sessions per year. The last 21 dates remain eligible for inference even though their targets have not fully matured.
- **Sample boundaries** use the last price needed by every training and validation label. Training labels end by 2022 and validation labels end by 2024. Preceding features supply context for the first held-out sequence without supplying earlier targets.

## Reproduce

Run `python scripts/run_pipeline.py` from the repository root. See [the full data](../reports/experiment_results.json) under `run.history_control`, `robustness.signal_stats` and `robustness.schedules`. The [short replay](replay.md) refits just linear and logistic regression.

The 2025–26 window had already been reviewed. The stock list is fixed and subject to survivorship bias. The MLP reached its 200-epoch training cap and used only the original seed. An independent follow-up would require fresh dates and a point-in-time stock universe.
