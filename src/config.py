"""Project-wide configuration values.

Every path, default ticker and column name used by the project lives here so
that the rest of the code does not repeat magic strings.
"""

from pathlib import Path

# Root folder of the project (the folder that contains src/, data/, tests/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data folders.
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Log folder (created on demand).
LOG_DIR = PROJECT_ROOT / "logs"

# Folder for tables and charts produced by the analysis step.
REPORTS_DIR = PROJECT_ROOT / "reports"

# Indian stocks used in the first phase of the project.
DEFAULT_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
]

# Default start date for a download. The end date defaults to today.
DEFAULT_START = "2018-01-01"

# Columns we keep for every ticker: Date, Open, High, Low, Close, Volume.
DATE_COLUMN = "Date"
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
TICKER_COLUMN = "Ticker"

# Frequency of the downloaded bars.
DEFAULT_INTERVAL = "1d"

# ---------------------------------------------------------------------------
# Phase 3 - quantitative analysis
# ---------------------------------------------------------------------------

# The ratios we study: name -> (numerator column, denominator column).
RATIO_DEFINITIONS = {
    "Open/Close": ("Open", "Close"),
    "Open/Low": ("Open", "Low"),
    "High/Low": ("High", "Low"),
    "High/Close": ("High", "Close"),
}

# Target values each ratio is compared against. Change or extend these freely.
# A single list can also be passed at call time to use it for every ratio.
DEFAULT_RATIO_TARGETS = {ratio: [1.0] for ratio in RATIO_DEFINITIONS}

# How far from a target a ratio may be and still count as "close", as a
# fraction of the target: 0.05 means within 5% of the target value.
DEFAULT_RATIO_TOLERANCE = 0.05

# Number of bins used for the ratio distributions and histograms.
RATIO_HISTOGRAM_BINS = 20

# Columns added by the analysis step.
DAILY_RETURN_COLUMN = "Daily_Return_%"
CUMULATIVE_RETURN_COLUMN = "Cumulative_Return_%"
DRAWDOWN_COLUMN = "Drawdown_%"

# ---------------------------------------------------------------------------
# Phase 4 - charts
# ---------------------------------------------------------------------------

# Plotly layout template used by every chart.
DEFAULT_TEMPLATE = "plotly_white"

# Default chart height in pixels. Width is left to the dashboard.
CHART_HEIGHT = 480

# Candlestick and volume colours for up and down days.
UP_COLOR = "#26a69a"
DOWN_COLOR = "#ef5350"

# One colour per ticker, used by the comparison chart.
PALETTE = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
]

# Default window of the simple moving average drawn on the price charts.
DEFAULT_MA_WINDOW = 20

# ---------------------------------------------------------------------------
# Phase 5 - statistics
# ---------------------------------------------------------------------------

# How close to zero a p-value has to be to call a series stationary.
ADF_SIGNIFICANCE_LEVEL = 0.05

# "c" = constant only, "ct" = constant and trend, "ctt" = constant, trend and
# trend^2. "c" is the usual choice for a price ratio.
ADF_REGRESSION = "c"
ADF_AUTOLAG = "AIC"

# Minimum number of observations needed to run the ADF test.
ADF_MIN_OBSERVATIONS = 30

# Default window for the rolling mean, rolling standard deviation and the
# rolling Z-score.
DEFAULT_ROLLING_WINDOW = 20

# Name of the calculated price ratio column.
RATIO_COLUMN = "Price_Ratio"

# ---------------------------------------------------------------------------
# Phase 6 - trading signals
# ---------------------------------------------------------------------------

# The two moving averages used for the Golden and Death Cross.
FAST_MA_WINDOW = 15
SLOW_MA_WINDOW = 50
MA_COLUMN_PREFIX = "MA_"

# A Z-score below this value is a potential buy, above the other one a
# potential sell. Anything in between means hold.
ZSCORE_BUY_THRESHOLD = -2.0
ZSCORE_SELL_THRESHOLD = 2.0

# The only three labels this project ever produces. Signals are observations,
# never orders: nothing here places a trade.
SIGNAL_BUY = "BUY"
SIGNAL_SELL = "SELL"
SIGNAL_HOLD = "HOLD"

# Names of the cross events and of the indicators behind a signal.
GOLDEN_CROSS = "Golden Cross"
DEATH_CROSS = "Death Cross"
MA_CROSS_INDICATOR = "MA_Cross"
ZSCORE_INDICATOR = "Z_Score"
RATIO_ZSCORE_INDICATOR = "Ratio_Z_Score"

# Every signal frame has these columns, in this order. Ticker holds the stock
# ticker, or the pair for ratio based signals such as "TCS.NS/INFY.NS".
SIGNAL_COLUMNS = [
    DATE_COLUMN,
    TICKER_COLUMN,
    "Indicator",
    "Indicator_Value",
    "Signal",
    "Reason",
]

# ---------------------------------------------------------------------------
# Phase 7 - machine learning
# ---------------------------------------------------------------------------

# The label we want to predict: 1 when tomorrow's Close is above today's, 0
# otherwise.
TARGET_COLUMN = "Target"

# 1 means "the price goes up tomorrow", 0 means "the price does not go up".
TARGET_UP = 1
TARGET_DOWN = 0

# Days used for the multi-day returns.
RETURN_WINDOWS = [5, 10, 20]

# Days used for the moving averages that go into the model.
MA_WINDOWS = [5, 10, 20]

# Days used for the volatility features.
VOLATILITY_WINDOWS = [5, 20]

# Days used for the Relative Strength Index.
RSI_WINDOW = 14

# The exact columns the model is allowed to see, in a readable order.
FEATURE_COLUMNS = [
    DAILY_RETURN_COLUMN,
    "Previous_Daily_Return_%",
    "Return_5d_%",
    "Return_10d_%",
    "Return_20d_%",
    "MA_5",
    "MA_10",
    "MA_20",
    "Volatility_5d_%",
    "Volatility_20d_%",
    "Volume_Change_%",
    "RSI_14",
]

# The last 20% of the trading days are kept aside for testing. The split never
# shuffles, so the model is always tested on dates it has never seen.
TEST_SIZE = 0.2

# Keeps the Random Forest results identical from one run to the next.
RANDOM_STATE = 42

# Random Forest settings. Small trees on purpose: they are easier to explain.
RANDOM_FOREST_TREES = 200
RANDOM_FOREST_MAX_DEPTH = 8

# ---------------------------------------------------------------------------
# Phase 8 - backtesting the machine learning strategy
# ---------------------------------------------------------------------------

# Money the simulation starts with.
STARTING_CAPITAL = 100_000.0

# Trading days in a year, used to turn daily numbers into yearly ones.
TRADING_DAYS_PER_YEAR = 252

# Days in a year, used to work out the compounded yearly return.
CALENDAR_DAYS_PER_YEAR = 365.25

# Yearly risk-free rate used in the Sharpe ratio, as a fraction (0.05 = 5%).
# Set to 0.0 to compare the strategy with plain zero-risk returns.
ANNUAL_RISK_FREE_RATE = 0.0

# Brokerage plus stamp duty charged on every buy and every sell, as a fraction
# of the traded amount (0.001 = 0.1%). Costs are optional in the code, but
# leaving them out would make a strategy that trades daily look far too good.
TRANSACTION_COST = 0.001

# A prediction of 1 means hold the stock, a prediction of 0 means hold the cash.
POSITION_LONG = 1
POSITION_CASH = 0

# The four actions the strategy can take, and what each one means:
#   BUY        prediction 1 and no position held      -> buy today
#   HOLD_LONG  prediction 1 and already long         -> do nothing
#   EXIT       prediction 0 and a position was held  -> sell today
#   HOLD_CASH  prediction 0 and already flat         -> do nothing
STRATEGY_BUY = "BUY"
STRATEGY_HOLD_LONG = "HOLD_LONG"
STRATEGY_EXIT = "EXIT"
STRATEGY_HOLD_CASH = "HOLD_CASH"
STRATEGY_ACTIONS = [
    STRATEGY_BUY,
    STRATEGY_HOLD_LONG,
    STRATEGY_EXIT,
    STRATEGY_HOLD_CASH,
]

# Outcome of a finished round trip.
TRADE_WIN = "WIN"
TRADE_LOSS = "LOSS"
TRADE_FLAT = "BREAKEVEN"

# Names of the models the command line tool can trade with.
MODEL_LOGISTIC = "logistic_regression"
MODEL_RANDOM_FOREST = "random_forest"

# Walk-forward settings: the model is retrained every REFIT_EVERY trading days
# on everything that was known by then, and predicts the next days from that.
REFIT_EVERY = 20
MIN_TRAIN_ROWS = 120
