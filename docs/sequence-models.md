# Do recurrent networks improve stock ranking?

The reference comparison uses a fixed universe of 40 US equities. It asks whether a 20-session sequence of eight price and volume factors improves on today's factor values. Both recurrent models and the linear baseline predict next-close-to-future-close returns with squared error.

## What changes between models

| Component | Linear regression | LSTM and GRU |
|---|---|---|
| Input for date t | Eight features at close t | Eight features per close from t−19 through t |
| Target | Return from t+1 to t+21 | Same |
| Scaling | Fit on training rows | Fit on training windows |
| Fit | Ordinary least squares | One 32-unit recurrent layer, dropout in the prediction head, Adam and validation MSE |
| Selection | Fixed specification | Best validation weights with patience of five epochs |

The 2022 training cutoff and 2024 validation cutoff apply to label availability. Windows can use earlier features across a boundary. The last 21 dates without realized targets remain eligible for scoring. Daily rank IC uses the 473 dates with complete forward returns. Portfolio returns use 493 daily observations.

The MLP and the probability of a top-tercile return from logistic regression are additional tabular checks. All models share the same fill rule and fee calculation.

## What happened

At the original first signal, annualized net Sharpe was **0.64 for linear regression, −0.32 for LSTM and −0.54 for GRU**. The main schedule contained just 13 fills. To check how much that choice mattered, I delayed the first signal by each possible offset in a 40-session cycle and held cash before entry. Every run ends on the same date.

| Model | Median Sharpe | Starts beating linear regression on Sharpe |
|---|---:|---:|
| Linear regression | 0.54 | — |
| LSTM | −0.16 | 7 of 40 |
| GRU | 0.39 | 17 of 40 |

![Sensitivity to start date](../reports/start_dates.png)

The recurrent networks showed no consistent advantage in this experiment. Several GRU schedules did outperform. The shared dates and single seed limit the inference. The MLP also reached its training cap. A stronger follow-up would fix the settings in advance and evaluate several seeds on later, unseen data with historical index membership.

## Reproduce

Run `python scripts/run_pipeline.py` from the repository root. See the [portfolio report](../reports/backtest_report.md), [training and start-by-start metrics](../reports/sequence_experiment.json) and [input windows](../src/ai_finance/sequence_models.py).
