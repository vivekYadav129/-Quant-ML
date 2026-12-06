"""The six KPI cards across the top of the dashboard.

Each card is described once, in a `Kpi` record, so the label, the unit and the
formatting live in one place. `build_kpis` fills those records from the market
data and the backtest summary, and records which of the two each number came
from, so a fallback figure is never passed off as a strategy result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.analysis.performance import cumulative_return, max_drawdown, volatility
from src.config import DATE_COLUMN, TRADING_DAYS_PER_YEAR

# What counts as a coin toss, for the accuracy card.
COIN_ACCURACY = 50.0

# Where a card's number came from. A price-history fallback is a plain buy and
# hold on the selected dates, not the ML strategy, and the caption says so.
SOURCE_BACKTEST = "backtest"
SOURCE_PRICES = "price history"
SOURCE_ACCURACY = "walk-forward accuracy"


@dataclass(frozen=True)
class Kpi:
    """One card on screen.

    Attributes:
        key: Stable identifier, used in tests and CSS hooks.
        label: The caption shown above the number.
        value: The formatted number, already a string.
        raw: The number itself, so a test can check the arithmetic.
        unit: Rupees, percent, a ratio, or an empty string.
        help: Tooltip text explaining what the number means.
        source: Which calculation produced the number.
    """

    key: str
    label: str
    value: str
    raw: float
    unit: str = ""
    help: str = ""
    source: str = ""

    @property
    def is_available(self) -> bool:
        """False when the number could not be computed."""
        return bool(np.isfinite(self.raw))


def rupees(value: Any) -> str:
    """Format a number the way the rest of the project writes rupees."""
    if value is None or not np.isfinite(float(value)):
        return "n/a"
    return f"{float(value):,.0f}"


def percent(value: Any, places: int = 2) -> str:
    """Format a percentage, keeping the sign so losses read as losses."""
    if value is None or not np.isfinite(float(value)):
        return "n/a"
    return f"{float(value):+,.{places}f}%"


def plain_percent(value: Any, places: int = 2) -> str:
    """Format a percentage that is a size, not a gain: volatility, accuracy."""
    if value is None or not np.isfinite(float(value)):
        return "n/a"
    return f"{float(value):,.{places}f}%"


def ratio(value: Any, places: int = 2) -> str:
    """Format a unitless ratio such as the Sharpe ratio."""
    if value is None or not np.isfinite(float(value)):
        return "n/a"
    return f"{float(value):+,.{places}f}"


def _latest_close(prices: pd.DataFrame) -> float:
    """The most recent close in the series."""
    if prices is None or prices.empty or "Close" not in prices.columns:
        return float("nan")
    ordered = prices.sort_values(DATE_COLUMN)
    return float(ordered["Close"].iloc[-1])


def _number(summary: dict, key: str) -> float:
    """Read one summary number, treating a missing or unusable key as NaN."""
    if not summary:
        return float("nan")
    value = summary.get(key, float("nan"))
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _price_history_fallback(prices: pd.DataFrame) -> dict:
    """Buy-and-hold style numbers for when no backtest summary is available.

    Only the three figures that have a plain meaning on a price series are
    computed: total return, yearly volatility and worst drawdown. Sharpe needs
    a portfolio to divide, so it is left out on purpose.
    """
    fallback = {"Total_Return_%": float("nan"), "Sharpe_Ratio": float("nan")}
    if prices is None or len(prices) < 2 or "Close" not in prices.columns:
        return fallback

    first = float(prices["Close"].iloc[0])
    if first <= 0:
        return fallback

    fallback["Total_Return_%"] = cumulative_return(prices)
    fallback["Annualized_Volatility_%"] = volatility(prices) * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    fallback["Max_Drawdown_%"] = max_drawdown(prices)
    return fallback


def build_kpis(
    prices: pd.DataFrame,
    summary: dict | None = None,
    accuracy_pct: float | None = None,
    capital: float | None = None,
) -> list[Kpi]:
    """Build the six cards, in the order they appear on screen.

    Return, volatility, Sharpe and drawdown come from the backtest summary when
    there is one. When there is not, return, volatility and drawdown fall back to
    plain buy-and-hold numbers on the selected price series, and the card records
    that it did. Current price and accuracy are independent of the backtest.

    Args:
        prices: Market data for one ticker, sorted by date.
        summary: The summary dict from src.backtesting, if a backtest ran.
        accuracy_pct: Walk-forward direction accuracy, 0-100.
        capital: The starting money used, for the tooltip only.

    Returns:
        Six Kpi records: Current Price, Total Return, Volatility, Sharpe Ratio,
        Maximum Drawdown, ML Accuracy.
    """
    summary = summary or {}
    fallback = _price_history_fallback(prices)

    def pick(key: str) -> tuple[float, str]:
        """The backtest number if it is there and usable, else the fallback."""
        value = _number(summary, key)
        if np.isfinite(value):
            return value, SOURCE_BACKTEST
        return fallback.get(key, float("nan")), SOURCE_PRICES

    total_return, return_source = pick("Total_Return_%")
    volatility_value, volatility_source = pick("Annualized_Volatility_%")
    drawdown, drawdown_source = pick("Max_Drawdown_%")
    sharpe, sharpe_source = pick("Sharpe_Ratio")

    current_price = _latest_close(prices)
    accuracy = float("nan") if accuracy_pct is None else float(accuracy_pct)

    if capital is not None and np.isfinite(current_price) and capital > 0:
        price_help = f"Latest close. The backtest started with Rs {capital:,.0f}."
    else:
        price_help = "Latest close in the selected date range."

    return [
        Kpi(
            key="current_price",
            label="Current Price",
            value=rupees(current_price),
            raw=current_price,
            unit="INR",
            help=price_help,
        ),
        Kpi(
            key="total_return",
            label="Total Return",
            value=percent(total_return),
            raw=total_return,
            unit="%",
            help=_return_help(return_source),
            source=return_source,
        ),
        Kpi(
            key="volatility",
            label="Volatility",
            value=plain_percent(volatility_value),
            raw=volatility_value,
            unit="%",
            help=(
                "How far the portfolio value swings on a typical day, scaled to "
                "a year. Lower is calmer."
            ),
            source=volatility_source,
        ),
        Kpi(
            key="sharpe_ratio",
            label="Sharpe Ratio",
            value=ratio(sharpe),
            raw=sharpe,
            unit="",
            help=(
                "Return earned per unit of volatility. Negative means the "
                "swings were bigger than the gains. Needs a backtest."
            ),
            source=sharpe_source,
        ),
        Kpi(
            key="max_drawdown",
            label="Maximum Drawdown",
            value=percent(drawdown),
            raw=drawdown,
            unit="%",
            help=(
                "The worst fall from a peak before recovering. This is what the "
                "strategy would have felt like at its worst moment."
            ),
            source=drawdown_source,
        ),
        Kpi(
            key="ml_accuracy",
            label="ML Accuracy",
            value=plain_percent(accuracy),
            raw=accuracy,
            unit="%",
            help=(
                f"How often the model called tomorrow's direction right. A coin "
                f"guess scores {COIN_ACCURACY:.0f}%, so anything near that is no "
                "better than chance."
            ),
            source=SOURCE_ACCURACY,
        ),
    ]


def _return_help(source: str) -> str:
    """Explain where the return figure came from."""
    if source == SOURCE_BACKTEST:
        return (
            "Money gained or lost by the ML strategy over the backtest window, "
            "against the starting capital."
        )
    return (
        "Buy and hold on the selected dates, because there was too little data to "
        "run the ML backtest."
    )


def kpis_by_key(kpis: list[Kpi]) -> dict[str, Kpi]:
    """Index the cards by key, for tests and for section lookups."""
    return {kpi.key: kpi for kpi in kpis}


def accuracy_verdict(accuracy_pct: float) -> str:
    """Describe the accuracy against a coin toss, in one short phrase.

    Returns:
        A phrase such as 'better than a coin', 'about a coin toss' or 'worse
        than a coin toss'.
    """
    if accuracy_pct is None or not np.isfinite(float(accuracy_pct)):
        return "not available"
    value = float(accuracy_pct)
    if value > COIN_ACCURACY + 1:
        return "better than a coin"
    if value >= COIN_ACCURACY - 1:
        return "about a coin toss"
    return "worse than a coin toss"


def accuracy_caption(accuracy_pct: float) -> str:
    """A one-line sentence for under the accuracy chart."""
    if accuracy_pct is None or not np.isfinite(float(accuracy_pct)):
        return "The model has not been scored yet."
    value = float(accuracy_pct)
    return (
        f"The model called the next day's direction right {value:.1f}% of the "
        f"time, {accuracy_verdict(value)}."
    )


def fallback_notice(kpis: list[Kpi]) -> str | None:
    """Warn when any risk card is showing price history instead of a backtest.

    Returns:
        A sentence to show above the cards, or None when a backtest supplied all
        of them.
    """
    keyed = kpis_by_key(kpis)
    fallbacks = [
        keyed[key].label
        for key in ("total_return", "volatility", "max_drawdown")
        if key in keyed and keyed[key].source == SOURCE_PRICES
    ]
    if not fallbacks:
        return None
    listed = ", ".join(fallbacks)
    return (
        f"{listed} {'are' if len(fallbacks) > 1 else 'is'} plain buy and hold on "
        "the selected dates: there was not enough history to run the ML backtest."
    )


# Kept so a section can hand in a custom formatter without importing anything
# else. Not part of the dashboard's public surface.
Formatter = Callable[[Any], str]

__all__ = [
    "COIN_ACCURACY",
    "SOURCE_ACCURACY",
    "SOURCE_BACKTEST",
    "SOURCE_PRICES",
    "Formatter",
    "Kpi",
    "accuracy_caption",
    "accuracy_verdict",
    "build_kpis",
    "fallback_notice",
    "kpis_by_key",
    "percent",
    "plain_percent",
    "ratio",
    "rupees",
]
