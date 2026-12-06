# QuantEdge ML — AI-Based Stock Market Analysis and Trading Signal Prediction

## Project Overview
QuantEdge ML is a beginner-friendly quantitative trading project built for learning and academic purposes. It focuses on stock market data analysis, feature engineering, traditional machine learning models, and generating simple trading signals. This is an independent implementation inspired by quantitative trading concepts (not a direct copy).

## Objectives
- Fetch and preprocess historical stock market data using `yfinance`
- Perform exploratory data analysis (EDA) and technical analysis
- Engineer meaningful features from price/volume data
- Build and evaluate traditional ML models for trend/signal prediction (no deep learning)
- Backtest trading strategies based on generated signals
- Visualize insights through an interactive Streamlit dashboard

## Tech Stack
- Python 3.11+
- Pandas, NumPy
- yfinance
- Matplotlib, Plotly
- Scikit-learn
- Statsmodels
- Streamlit

## Project Structure
- `data/raw/` - Original downloaded data (never modified)
- `data/processed/` - Cleaned and transformed datasets
- `notebooks/` - Exploratory notebooks and prototyping
- `scripts/` - Command line tools
- `reports/` - Tables and charts produced by the analysis step
- `src/` - Modular source code
  - `config.py` - Paths, default tickers, column names
  - `data/` - Data ingestion and preprocessing
  - `analysis/` - EDA and statistical/technical analysis
  - `features/` - Feature engineering
  - `models/` - Traditional ML models
  - `backtesting/` - Strategy backtesting
  - `utils/` - Utility functions
- `dashboard/` - Streamlit application
- `tests/` - Unit tests
- `requirements.txt` - Dependencies
- `.gitignore` - Ignore rules

## Setup
1. Clone the repository
2. Create a virtual environment (recommended)
3. Install dependencies: `pip install -r requirements.txt`
4. Run notebooks in `notebooks/` for exploration
5. Download data: `python scripts/download_data.py`
6. Launch dashboard: `streamlit run dashboard/app.py`

## Phase 2 - Historical Market Data Collection
Downloads Date, Open, High, Low, Close and Volume for any number of tickers
with `yfinance` and stores them in `data/raw/`.

### Files
- `src/config.py` - Default tickers, default start date, column names, paths
- `src/utils/logging_config.py` - `setup_logging()` and `get_logger()`
- `src/data/downloader.py` - Reusable download, cleaning and storage functions
- `scripts/download_data.py` - Command line entry point
- `tests/test_downloader.py` - Unit tests (no internet needed)

### Run
```bash
# The 5 default Indian stocks, from 2018-01-01 up to today
python scripts/download_data.py

# Pick your own tickers and dates
python scripts/download_data.py --tickers RELIANCE.NS TCS.NS --start 2020-01-01 --end 2024-01-01

# Other options
python scripts/download_data.py --output-dir data/raw --no-save --log-level DEBUG --log-file logs/downloader.log
```

Output files land in `data/raw/`:
- `RELIANCE_NS_2020-01-01_2024-01-01.csv` - one file per ticker
- `all_tickers_2020-01-01_2024-01-01.csv` - every ticker in one table

Note: as in yfinance, the end date is exclusive.

### Use from Python
```python
from src.data.downloader import download_market_data, download_stock_data
from src.utils.logging_config import setup_logging

setup_logging(log_level="INFO")

one = download_stock_data("RELIANCE.NS", start="2020-01-01", end="2024-01-01")
many = download_market_data(["TCS.NS", "INFY.NS"], start="2020-01-01", end="2024-01-01")
```

### Error handling
- Invalid symbols are skipped with a warning
- A failed download is logged and skipped; other tickers continue
- Missing values and duplicate dates are dropped with a warning
- Empty results raise `EmptyDataError`, network problems raise `DownloadFailedError`

### Test
```bash
python -m pytest
python -m pytest tests/test_downloader.py -v
```

## Phase 3 - Quantitative Market Analysis
For every selected stock the analysis step calculates the OHLC ratios, how often
each ratio lands near a target value, and the classic return/risk metrics. No
machine learning is involved.

### Ratios and targets
| Ratio | Meaning |
|---|---|
| `Open/Close` | How far the open sits from the close |
| `Open/Low` | How far the open sits from the low |
| `High/Low` | Size of the daily range |
| `High/Close` | Where the close sits inside the daily range |

A ratio counts as a "hit" when it is within `tolerance` of a target, where the
tolerance is a fraction of the target. `1.0` with a tolerance of `0.05` matches
everything between 0.95 and 1.05.

Targets are configurable in three places (later arguments win):
1. `src/config.py` - `DEFAULT_RATIO_TARGETS`, `DEFAULT_RATIO_TOLERANCE`
2. Command line - `--targets`, `--ratio-targets`, `--tolerance`
3. Python - `targets=` and `tolerance=` arguments of the functions

### Return and risk metrics
Daily return, cumulative return, average return, volatility (standard deviation
of daily returns), maximum drawdown (deepest fall from a running peak, negative),
highest daily gain and highest daily loss. The dates of those extreme days are
reported as well.

### Files
- `src/data/loader.py` - reads the Phase 2 CSV files, downloads what is missing
- `src/analysis/ratios.py` - ratios, target frequencies, ratio distributions
- `src/analysis/performance.py` - returns, volatility, drawdown, best/worst day
- `src/analysis/reports.py` - summary tables, descriptive stats, `run_analysis()`
- `src/analysis/plots.py` - ratio histograms
- `scripts/analyze_market.py` - command line entry point
- `tests/test_ratios.py`, `tests/test_performance.py`, `tests/test_reports.py`, `tests/test_loader.py`

### Run
```bash
# Analyse the 5 default Indian stocks using the configured targets
python scripts/analyze_market.py --start 2024-01-01 --end 2024-06-30

# Custom targets for every ratio, and a tighter tolerance
python scripts/analyze_market.py --targets 1.0 1.05 --tolerance 0.02

# One target per ratio
python scripts/analyze_market.py --ratio-targets "Open/Close=1.0;High/Low=1.1"

# Only some ratios, no charts
python scripts/analyze_market.py --ratios Open/Close High/Low --no-plots
```

Output files:
- `reports/summary_table.csv` - one row per ticker: metrics + ratio frequencies
- `reports/performance_summary.csv` - the return metrics only
- `reports/ratio_targets.csv` - hits per ticker, ratio and target
- `reports/descriptive_stats.csv` - count, mean, std, min, quartiles, max
- `reports/ratio_distributions.csv` - histogram bins per ratio
- `reports/histograms/<TICKER>_ratios.png` - one chart per ticker
- `data/processed/analysis_frame.csv` - the enriched table for later phases

### Use from Python
```python
from src.analysis.reports import run_analysis
from src.data.loader import load_market_data

data = load_market_data(["TCS.NS"], start="2024-01-01", end="2024-06-30")
results = run_analysis(data, targets={"Open/Close": [1.0, 0.95]}, tolerance=0.02)

print(results["summary_table"])          # metrics + frequency columns
print(results["ratio_targets"])          # long table of hits
print(results["distributions"])          # ratio histogram bins
print(results["descriptive_stats"])      # statistics per ticker and column
```

## Phase 4 - Market Visualization
Interactive Plotly charts built from the same market DataFrames. Every function
takes a DataFrame plus a few options and returns a
`plotly.graph_objects.Figure`, which is exactly what Streamlit's
`st.plotly_chart()` expects.

### Charts
| Function | Chart |
|---|---|
| `candlestick_chart()` | Open/high/low/close candles with a volume subplot and optional moving average |
| `closing_price_chart()` | Closing price line, one line per ticker, optional moving average |
| `volume_chart()` | Daily volume bars, green on up days and red on down days |
| `daily_return_chart()` | Daily percentage return bars with the average marked |
| `cumulative_return_chart()` | Growth against the first day, filled area for a single ticker |
| `stock_comparison_chart()` | Several stocks on one axis, rebased to 100 by default |
| `ratio_distribution_chart()` | Ratio histograms with the target areas highlighted |

Helpers: `build_dashboard_figures()` returns all seven charts at once,
`available_tickers()` and `date_bounds()` fill Streamlit widgets,
`empty_figure()` shows a message when there is no data.

### Configuration
Every function accepts `ticker`, `title`, `height` and `template`; the price
charts also accept `ma_window`. The return and ratio columns are calculated on
the fly when they are missing, so a raw CSV from Phase 2 can be passed directly.
Colors and defaults live in `src/config.py` (`UP_COLOR`, `DOWN_COLOR`, `PALETTE`,
`CHART_HEIGHT`, `DEFAULT_TEMPLATE`, `DEFAULT_MA_WINDOW`).

### Files
- `src/analysis/visualization.py` - all chart functions
- `tests/test_visualization.py` - unit tests for the charts

### Use from Python
```python
from src.analysis.visualization import candlestick_chart, build_dashboard_figures
from src.data.loader import load_market_data

data = load_market_data(["TCS.NS"], start="2024-01-01", end="2024-06-30")

figure = candlestick_chart(data, ticker="TCS.NS", ma_window=20)
figure.write_html("candles.html")            # standalone file
figures = build_dashboard_figures(data, ticker="TCS.NS")
```

### Use in Streamlit
```python
import streamlit as st
from src.analysis.visualization import build_dashboard_figures

data = load_market_data(stocks, start=start_date, end=end_date)
for name, figure in build_dashboard_figures(data, ticker=selected).items():
    st.subheader(name)
    st.plotly_chart(figure, use_container_width=True)
```

## Phase 5 - Statistical Analysis
Two stocks, their price ratio, and the Augmented Dickey-Fuller (ADF) test that
answers a simple question: does the ratio stay around a fixed average
(stationary), or does it wander off over time (a random walk)?

### The module: `src/analysis/statistics.py`
| Function | What it does |
|---|---|
| `price_ratio(df, ticker_a, ticker_b)` | Price of A divided by price of B, aligned on shared dates |
| `align_prices(df, ticker_a, ticker_b)` | Both price series on the dates they have in common |
| `adf_test(series)` | Runs the ADF test and returns the statistic, p-value and critical values |
| `pairs_ratio_analysis(df, a, b)` | Ratio plus ADF test plus rolling statistics in one call |
| `rolling_mean()` / `rolling_std()` | Moving average and moving standard deviation |
| `z_score()` / `rolling_z_score()` | Distance from the mean, whole sample or per window |
| `add_rolling_statistics(df, window)` | Adds all four columns to a DataFrame |

`adf_test()` returns an `ADFResult` with `adf_statistic`, `p_value`,
`used_lag`, `observations`, `critical_values` (`1%`, `5%`, `10%`), the
`is_stationary` decision, and two ready-to-print strings: `summary()` and
`explanation()`. The decision rule is the usual one: the series is stationary
when the p-value is below the significance level (5% by default).

### Command line
```bash
python scripts/analyze_pairs.py HDFCBANK.NS ICICIBANK.NS --start 2024-01-01 --end 2024-06-30
python scripts/analyze_pairs.py RELIANCE.NS TCS.NS --window 60 --regression ct --save
```
Useful flags: `--window`, `--column`, `--regression c|ct|ctt`, `--autolag AIC|BIC|t-statistic`,
`--significance`, `--save` (CSV of the ratio plus an HTML chart).

### Example output
```text
Augmented Dickey-Fuller test
  ADF statistic : -3.9102
  p-value       : 0.0098
  Lags used     : 1
  Observations  : 118
  Critical values:
      1% : -3.4865
      5% : -2.8862
     10% : -2.5799

Stationary at 5%: Yes

In simple words
----------------
What the test does: it checks whether a series stays around a stable average (stationary)
or wanders away over time (a random walk).
The HDFCBANK.NS / ICICIBANK.NS price ratio: the p-value (0.0098) is smaller than the
significance level (0.05), so we can reject the idea that the series wanders off randomly.
In plain words: the average level stays roughly the same over time, so the series keeps
coming back to its mean instead of drifting away.
Note: Stationarity does not mean a trading strategy will be profitable, but it is the
usual first check before looking for one.
```

### Chart
`ratio_chart(ratio, window=20)` in `src/analysis/visualization.py` draws the ratio,
its rolling mean, a plus/minus two standard deviation band, and the rolling
Z-score below it.

```python
from src.analysis.statistics import pairs_ratio_analysis
from src.analysis.visualization import ratio_chart

result = pairs_ratio_analysis(data, "HDFCBANK.NS", "ICICIBANK.NS")
print(result["summary"])
st.plotly_chart(ratio_chart(result["ratio"], window=20))
```

### Configuration
`src/config.py` holds `ADF_SIGNIFICANCE_LEVEL`, `ADF_REGRESSION`, `ADF_AUTOLAG`,
`ADF_MIN_OBSERVATIONS`, `DEFAULT_ROLLING_WINDOW` and `RATIO_COLUMN`. The test
needs at least 30 observations and refuses to run on a constant series.

## Phase 6 - Technical Trading Signals
Signals built from two moving averages and from the rolling Z-score. Nothing is
bought or sold: a signal is a note in a table, never an order.

### The rules
| Signal | Rule |
|---|---|
| Golden Cross | the 15-day MA moves **above** the 50-day MA |
| Death Cross | the 15-day MA moves **below** the 50-day MA |
| BUY (Z-score) | Z-score < -2, the price is unusually low |
| SELL (Z-score) | Z-score > +2, the price is unusually high |
| HOLD | anything in between |

### The module: `src/analysis/signals.py`
| Function | What it does |
|---|---|
| `moving_averages(df, fast=15, slow=50)` | Adds the `MA_15` and `MA_50` columns |
| `crossover_signals(df)` | One row per Golden or Death Cross, on the crossing day |
| `zscore_signals(df, window=20)` | BUY / SELL / HOLD from the rolling Z-score |
| `pair_signals(df, a, b)` | Same idea on the price ratio of two stocks |
| `generate_signals(df)` | Runs both strategies, returns crossovers, zscore and combined |
| `combine_signals(*frames)` | Merges signal tables into one, sorted by date |
| `count_signals(frame)` | Counts each label, for example `{"BUY": 3, "SELL": 1}` |

### Every signal has the same six columns
```
Date | Ticker | Indicator | Indicator_Value | Signal | Reason
```
`Ticker` holds the stock ticker, or the pair for ratio signals such as
`HDFCBANK.NS/ICICIBANK.NS`. `Indicator_Value` is the gap between the two moving
averages for a cross, or the Z-score itself. `Reason` is a sentence explaining
why the signal fired, for example:

> Golden Cross: the 15-day MA (747.33) moved above the 50-day MA (746.99), a gap
> of 0.34. The recent momentum is now stronger than the longer trend.

### Command line
```bash
python scripts/generate_signals.py --tickers TCS.NS INFY.NS HDFCBANK.NS
python scripts/generate_signals.py --pair HDFCBANK.NS ICICIBANK.NS --window 60 --save
```
Useful flags: `--fast`, `--slow`, `--window`, `--buy-threshold`,
`--sell-threshold`, `--include-hold` (also print the HOLD rows), `--save`,
`--rows`.

### Use from Python
```python
from src.analysis.signals import generate_signals

signals = generate_signals(data, include_hold=False)
print(signals["combined"].head())
```

### Two details worth knowing
- The Z-score uses only the last `window` days, so a signal never uses data from
  later days. `test_z_score_never_uses_future_data` proves it.
- A cross is reported only on the day the fast average changes sides. The first
  day where both averages exist is not treated as a cross, otherwise every
  steadily rising stock would produce a fake Golden Cross on day 50.
  `test_the_first_usable_day_is_not_a_cross` proves it.

### Configuration
`src/config.py` holds `FAST_MA_WINDOW`, `SLOW_MA_WINDOW`, `ZSCORE_BUY_THRESHOLD`,
`ZSCORE_SELL_THRESHOLD`, `SIGNAL_BUY/SELL/HOLD`, `SIGNAL_COLUMNS`,
`GOLDEN_CROSS`, `DEATH_CROSS` and the indicator names. Only those three labels
are ever produced, and a test enforces it.

## Phase 7 - Machine Learning Prediction
Two classical models predict whether **tomorrow's close is above today's**. No
neural network anywhere: the point is a result a reader can follow line by line.

### The target
```
Target = 1   if tomorrow's Close > today's Close
Target = 0   otherwise
```
The last day of the data has no tomorrow, so its target is empty and the row is
dropped. Only the target ever looks at tomorrow — see *Data leakage* below.

### The twelve features
Every number describes **today or the past only**.
| Feature | Meaning |
|---|---|
| `Daily_Return_%` | today against yesterday |
| `Previous_Daily_Return_%` | yesterday against the day before |
| `Return_5d_%`, `Return_10d_%`, `Return_20d_%` | today against n days ago |
| `MA_5`, `MA_10`, `MA_20` | moving averages of the close |
| `Volatility_5d_%`, `Volatility_20d_%` | standard deviation of recent daily returns |
| `Volume_Change_%` | today against yesterday |
| `RSI_14` | 14-day Relative Strength Index, 0 to 100 |

Each ticker is worked on separately, so one stock never borrows numbers from
another. The first 20 days have no `Return_20d_%` and are dropped as warm-up.

### The module: `src/features/`
| Function | What it does |
|---|---|
| `add_target(df)` | Adds `Target` from tomorrow's close |
| `add_features(df)` | Adds the twelve features |
| `build_dataset(df)` | Per ticker: adds both, drops the warm-up rows and the last day, sorts by date |
| `features_and_target(dataset)` | Splits the table into `X` (features) and `y` (target) |

### The module: `src/models/`
| Function | What it does |
|---|---|
| `chronological_split(dataset, test_size=0.2)` | Cuts by **date**, oldest days train the model, newest days test it |
| `create_logistic_regression()` | `StandardScaler` + `LogisticRegression` in one pipeline |
| `create_random_forest()` | 200 trees, depth 8, balanced class weights |
| `train_and_evaluate(dataset)` | Trains both, returns the tables below |
| `split_report(results)` | Train and test size, first and last date |
| `classification_metrics(y_true, y_pred)` | Accuracy, precision, recall, F1 |
| `confusion_matrix_frame(y_true, y_pred)` | The 2x2 table with readable labels |
| `baseline_predictions(y_train)` | Always predict the most common training outcome |

`train_and_evaluate()` returns `train`, `test`, `models`, `metrics_table`,
`baseline_accuracy`, `baseline_prediction`, `test_share_up`,
`test_majority_accuracy`, `confusion_matrices`, `predictions` and
`feature_importance`.

### Command line
```bash
python scripts/train_models.py
python scripts/train_models.py --tickers TCS.NS INFY.NS --start 2023-01-01
python scripts/train_models.py --test-size 0.3 --importance --save
```
Useful flags: `--tickers`, `--start`, `--end`, `--test-size`, `--random-state`,
`--trees`, `--max-depth`, `--importance`, `--save`, `--output-dir`,
`--no-download`, `--log-level`, `--log-file`.

### Use from Python
```python
from src.data.loader import load_market_data
from src.features import build_dataset
from src.models import train_and_evaluate

data = load_market_data(start="2024-01-01", end="2024-06-30")
results = train_and_evaluate(build_dataset(data))
print(results["metrics_table"].round(4))
```

### The split, and why a random split is wrong
A random split would put day 1 next to day 900 in the training set, and the model
would learn from days it is supposed to be tested on. So the days stay in order:
the oldest 80% train the model, the newest 20% test it, and **every test date is
later than every training date**. All tickers of one day stay on the same side.

### Data leakage
Leakage is when a feature accidentally contains the answer. Four tests guard it,
and they are the point of the feature module:
- editing tomorrow's price changes nothing about today's features
- editing the whole future changes nothing about the past
- appending more days changes nothing about the earlier rows
- a second ticker does not change the first ticker's rows
`test_only_the_target_knows_about_tomorrow` shows the contrast: the same edit does
change the target, which is exactly its job.

The rolling Z-score and every moving average use `.rolling()`, so they can only
look backwards.

### Reading the results
Five Indian stocks, 2024-01-01 to 2024-06-30, 495 usable rows, 12 features, 20%
chronological test split:
```
              Model  Accuracy  Precision  Recall     F1  True_Down  False_Up  False_Down  True_Up
Logistic Regression      0.40     0.6667  0.1538  0.2500         30         5          55       10
      Random Forest      0.51     0.6905  0.4462  0.5421         22        13          36       29
```
Neither model beats a coin toss on the test days. This is the honest result, and
it matches what the research literature reports for daily direction prediction:
one day is very hard to call from price alone.

The weakest training days were 46.8% up and the test days were 65.0% up, so the
majority baseline (always answer "down", the training majority) scored 0.35 on the
test days. Both models "beat" that number, which sounds good and means very
little: a strategy that knew the test set in advance would have scored 0.65. That
is why the CLI prints both numbers, and why the Random Forest at 0.51 is the more
honest story.

**Takeaway for the report:** the models learn real structure — the Random Forest
finds 45% of the up days it is shown, against 15% for the regression — but on a
half-year, five-stock sample of daily data neither beats a coin toss. Longer
history and more stocks would be the first thing to try.

### Configuration
`src/config.py` holds `TARGET_COLUMN`, `TARGET_UP`, `TARGET_DOWN`,
`RETURN_WINDOWS`, `MA_WINDOWS`, `VOLATILITY_WINDOWS`, `RSI_WINDOW`,
`FEATURE_COLUMNS`, `TEST_SIZE`, `RANDOM_STATE`, `RANDOM_FOREST_TREES` and
`RANDOM_FOREST_MAX_DEPTH`.

## Phase 8 - ML Trading Strategy and Backtesting
Phase 7 predicted a direction. Phase 8 turns that prediction into money: buy the
stock when the model says up, hold cash when it says down, and measure what that
would have been worth.

### The trading rule
```
Prediction = 1  ->  BUY if flat, or HOLD_LONG if already holding
Prediction = 0  ->  EXIT if holding, or HOLD_CASH if already in cash
```
Long or cash, never short and never leveraged. Four actions appear in the daily
table: `BUY`, `HOLD_LONG`, `EXIT`, `HOLD_CASH`.

### One day of lag, on purpose
A prediction is made at a day's close and the position is held **from that close
into the next**. The money for day `D+1` is decided by the model that knew only
data up to `D`. A position taken at the final close has no tomorrow to earn from,
so it earns nothing.

### Walk-forward predictions
`src/models/walk_forward.py` cuts the days into blocks of `REFIT_EVERY` (20) and,
before each block, fits the model on **every row dated strictly before the block
starts**. Every prediction carries a `Trained_Through` column holding the last
training date, and the code raises if that date is ever on or after the day being
predicted. `predictions.csv` shows both columns, so the no-leakage claim can be
checked by eye.

### The backtest window
The newest `TEST_SIZE` (20%) of trading days, the same unseen period Phase 7
scored. Inside it the model retrains every 20 days on whatever was known at the
time.

### What is measured
| Number | Meaning |
|---|---|
| `Final_Portfolio_Value` | portfolio value on the last day |
| `Total_Return_%` | overall gain or loss |
| `Annualized_Return_%` | that growth rate expressed per year |
| `Annualized_Volatility_%` | yearly size of the daily swings |
| `Sharpe_Ratio` | return earned per unit of volatility |
| `Max_Drawdown_%` | worst fall from a peak before recovering |
| `Number_Of_Trades` | completed round trips |
| `Winning_Trades` / `Losing_Trades` | trades above / below zero |
| `Win_Rate_%` | wins as a share of trades that closed |

### The benchmark
Buy & Hold runs through the same engine, on the same days, with the same
₹100,000 and the same costs: one purchase on the first day, never sold. That is
what makes the comparison fair.

### Costs
`TRANSACTION_COST` (0.001, i.e. 10 basis points) is charged on the value bought
or sold on every day the position changes. Turn it off with
`--transaction-cost 0`.

### Command line
```bash
# Backtest the default five stocks and write the report
python scripts/backtest_strategy.py --no-download --start 2018-01-01 --save

# The Logistic Regression model instead of the Random Forest
python scripts/backtest_strategy.py --model logistic_regression

# More retraining, different starting money
python scripts/backtest_strategy.py --refit-every 10 --capital 50000
```

### Use from Python
```python
from src.data.loader import load_market_data
from src.features import build_dataset
from src.backtesting import (
    average_summary, comparison_table, run_backtests, verdict,
)

data = load_market_data(["TCS.NS"])
dataset = build_dataset(data)

report = run_backtests(dataset, data, tickers=["TCS.NS"])

print(report["accuracy_pct"], "% of directions called right")
print(report["ml"]["TCS.NS"]["summary"]["Final_Portfolio_Value"])
print(verdict(report))
```

### Files
| File | Role |
|---|---|
| `src/models/walk_forward.py` | leak-free, periodically retrained predictions |
| `src/backtesting/engine.py` | equity curve, costs, cash/long positions, trade log |
| `src/backtesting/metrics.py` | every performance and trade number |
| `src/backtesting/strategy.py` | ML strategy, Buy & Hold, and the window |
| `src/backtesting/comparison.py` | comparison table, verdict, exported curves |
| `scripts/backtest_strategy.py` | command line and CSV output |
| `tests/test_backtesting.py` | 102 tests, arithmetic checked by hand |

### Reading the results
Run it on the downloaded data and the Random Forest calls direction about **49%
of the time**, against 50% for a coin. Over the same window the strategy ends
below Buy & Hold, because being right barely more than half the time does not pay
for roughly 97 trades of cost. Volatility and max drawdown are genuinely lower
than Buy & Hold, but that comes from sitting in cash on some days rather than from
knowing where prices were going.

That is the honest result, and it is the useful one: the backtest shows exactly how
much a barely-better-than-random signal loses once costs are counted. A model with
a real edge would show the same table with `Total Return %` above the benchmark.

### No real trading
Nothing in this phase connects to a broker, places an order, or holds a position.
The engine only multiplies and subtracts numbers on historical prices, and the
command line says so in its own output.

### Configuration
`src/config.py` holds `STARTING_CAPITAL`, `TRANSACTION_COST`, `TEST_SIZE`,
`REFIT_EVERY`, `MIN_TRAIN_ROWS`, `TRADING_DAYS_PER_YEAR`,
`CALENDAR_DAYS_PER_YEAR`, `ANNUAL_RISK_FREE_RATE`, `POSITION_LONG`,
`POSITION_CASH`, `STRATEGY_BUY`, `STRATEGY_HOLD_LONG`, `STRATEGY_EXIT`,
`STRATEGY_HOLD_CASH`, `TRADE_WIN`, `TRADE_LOSS` and `TRADE_FLAT`.

## Phase 9 - Streamlit Dashboard

### Running it
```bash
# Download the data first (Phase 2), then:
streamlit run dashboard/app.py
```

The page opens on one stock with a two-year window. Everything is drawn from the
same modules the command line scripts use, so the dashboard cannot show a number
the tests have not already checked.

### The sidebar
| Control | What it does |
|---|---|
| Stock | One of the five downloaded tickers, `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS` or `ICICIBANK.NS` |
| Start date / End date | The window the charts show |
| ML model | Random Forest or Logistic Regression, the same two as Phase 7 |
| Initial capital | The starting money for the backtest, default Rs 100,000 |

The controls are validated before any work starts: a reversed date range, an
unknown ticker or a zero capital is refused with a sentence rather than a
traceback.

### The eight sections
1. **Market Overview** - cumulative and daily returns
2. **Price Chart** - candlesticks with the 20-day moving average, and volume
3. **Technical Indicators** - MA 5 and 20, RSI 14, volume change
4. **Quantitative Analysis** - how close each price ratio comes to its target of 1.0
5. **Statistical Analysis** - rolling mean, deviation and Z-score, plus an ADF stationarity test on daily returns
6. **Trading Signals** - golden and death crosses, Z-score buys and sells, with counts
7. **ML Prediction** - walk-forward accuracy, a per-day position chart, the confusion counts and feature importances
8. **Backtest Results** - the Phase 8 equity curve against Buy & Hold, the drawdown, the summary table and every trade

### The six KPI cards
Current Price, Total Return, Volatility, Sharpe Ratio, Maximum Drawdown and ML
Accuracy sit across the top. Four of them come from the backtest, so the model and
the backtest run before the cards are drawn.

When the date range is too short for a backtest there is no Sharpe ratio to show,
because a Sharpe needs a portfolio to divide. Rather than invent one, those cards
fall back to plain buy-and-hold arithmetic on the selected prices and a warning
appears above them naming which cards fell back and why.

### Caching
Loading data, building features, the walk-forward predictions and the backtest are
each wrapped in `st.cache_data`. Walking forward refits the model twenty times over
a long history, which takes a few seconds; caching it means changing a chart or
opening the page again does not pay that cost again. The cache key is the validated
sidebar record, so any change to any control re-runs it.

### Layout
```
src/dashboard/inputs.py     the sidebar choices, validated into one frozen record
src/dashboard/kpis.py       the six cards, and where each number came from
src/dashboard/figures.py    every Plotly figure
src/dashboard/sections.py   the eight section builders
dashboard/app.py            layout only: widgets, caching, st calls
tests/test_dashboard.py     83 tests
```

`src/dashboard` imports nothing from Streamlit. The page is a thin layer over pure
functions that return a `Section` of tables, figures and metrics, so all the logic
is covered by `pytest` and none of it needs a browser. `tests/test_dashboard.py`
also checks the rule that matters most: for every predicted day,
`Trained_Through` is strictly earlier than the date predicted.

### No advanced AI
No DL, LSTM, Transformers, RL or generative AI here either. The dashboard plots the
Logistic Regression and Random Forest predictions from Phase 7 and the backtest from
Phase 8; it does not add a model of its own. There is no broker connection and no
order is ever placed.

## Notes
- Phases completed: project structure, market data downloader, market analysis, charts, statistical analysis, trading signals, machine learning prediction, ML trading strategy and backtesting, and a Streamlit dashboard.
- Constraints: No DL, LSTM, Transformers, RL, Generative AI, or complex cloud architecture. Phases 7 to 9 use only Logistic Regression and a Random Forest from scikit-learn, and no broker is ever contacted.
