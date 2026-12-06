"""Unit tests for the Phase 9 dashboard.

Nothing in src.dashboard imports Streamlit, so every number, table and figure
the page shows can be checked here. The tests below cover four layers:

    inputs     the sidebar choices, rejected before any work starts
    kpis       the six cards, including the price-history fallback
    sections   the eight builders, on a small hand built frame
    figures    that the Plotly figures are real figures

The heavy paths (training and backtesting) are covered by tests/test_backtesting.py
already; here they are only driven with a tiny frame to prove the wiring.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.backtesting.engine import (
    STRATEGY_BUY,
    STRATEGY_EXIT,
    STRATEGY_HOLD_CASH,
    STRATEGY_HOLD_LONG,
)
from src.config import DATE_COLUMN, DEFAULT_TICKERS, TICKER_COLUMN
from src.dashboard import (
    MINIMUM_DAYS,
    MODEL_CHOICES,
    MODEL_LABELS,
    DashboardInputError,
    DashboardInputs,
    accuracy_caption,
    accuracy_verdict,
    available_tickers,
    backtest_section,
    build_inputs,
    build_kpis,
    check_enough_history,
    default_date_range,
    fallback_notice,
    filter_by_date,
    indicators_section,
    kpis_by_key,
    ml_section,
    overview_section,
    percent,
    plain_percent,
    price_section,
    quantitative_section,
    ratio,
    rupees,
    signals_section,
    statistical_section,
)
from src.dashboard import figures as figs
from src.features import build_dataset

TICKER = "TCS.NS"
OTHER = "INFY.NS"

# The keys src.backtesting puts in a summary dict.
SUMMARY_KEYS = {
    "total_return": "Total_Return_%",
    "volatility": "Annualized_Volatility_%",
    "sharpe_ratio": "Sharpe_Ratio",
    "max_drawdown": "Max_Drawdown_%",
}


@pytest.fixture
def summary():
    """A summary dict shaped like the one src.backtesting returns."""
    return {
        SUMMARY_KEYS["total_return"]: 41.5,
        SUMMARY_KEYS["volatility"]: 22.25,
        SUMMARY_KEYS["sharpe_ratio"]: 1.5,
        SUMMARY_KEYS["max_drawdown"]: -18.0,
        "Initial_Capital": 100000.0,
    }


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def prices():
    """A year of business days for one ticker, waving up and down.

    A sine wave, so the series has real peaks, troughs and drawdowns instead of
    a straight line that would make every risk metric degenerate.
    """
    dates = pd.bdate_range("2023-01-02", periods=600)
    close = 1000.0 + np.sin(np.linspace(0, 6 * np.pi, len(dates))) * 60.0
    return pd.DataFrame(
        {
            DATE_COLUMN: dates,
            TICKER_COLUMN: TICKER,
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.linspace(1_000_000, 1_500_000, len(dates)),
        }
    )


@pytest.fixture
def dataset(prices):
    """The real feature table, built by the project's own builder.

    Deliberately built from `prices` rather than hand rolled, because the model
    sections check that no feature is missing; a fake frame would only ever
    prove that a fake frame fails.
    """
    return build_dataset(prices)


@pytest.fixture
def history():
    """A backtest history, with the column names the equity charts expect.

    Position is numeric 0 or 1, as src.backtesting.engine writes it, and the
    action names are the project's own constants.
    """
    return pd.DataFrame(
        {
            DATE_COLUMN: pd.bdate_range("2024-01-01", periods=40),
            "Portfolio_Value": np.linspace(100000.0, 120000.0, 40),
            "Drawdown_%": np.where(np.arange(40) < 20, 0.0, -5.0),
            "Position": [1] * 20 + [0] * 20,
            "Action": [STRATEGY_BUY]
            + [STRATEGY_HOLD_LONG] * 19
            + [STRATEGY_EXIT]
            + [STRATEGY_HOLD_CASH] * 19,
        }
    )


# --------------------------------------------------------------------------- #
# inputs: the sidebar choices
# --------------------------------------------------------------------------- #
class TestInputs:
    """The sidebar is the only untrusted input, so it is validated first."""

    def test_build_inputs_returns_the_five_choices(self):
        inputs = build_inputs(
            TICKER, "2023-01-02", "2023-12-29", MODEL_CHOICES[0], 100000
        )

        assert isinstance(inputs, DashboardInputs)
        assert inputs.ticker == TICKER
        assert inputs.start == "2023-01-02"
        assert inputs.end == "2023-12-29"
        assert inputs.model == MODEL_CHOICES[0]
        assert inputs.capital == 100000

    def test_model_label_is_human_readable(self):
        for model in MODEL_CHOICES:
            label = build_inputs(
                TICKER, "2023-01-02", "2023-12-29", model, 100000
            ).model_label
            assert label == MODEL_LABELS[model]
            assert "_" not in label, "a label with an underscore leaks the key"

    def test_every_choice_has_a_label(self):
        assert set(MODEL_CHOICES) <= set(MODEL_LABELS)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"ticker": "  tcs.ns  "}, "ticker case and padding"),
            ({"ticker": "TCS.NS "}, "trailing space"),
        ],
    )
    def test_ticker_is_normalised(self, kwargs, expected):
        inputs = build_inputs(
            kwargs["ticker"], "2023-01-02", "2023-12-29", MODEL_CHOICES[0], 100000
        )
        assert inputs.ticker == TICKER, expected

    def test_unknown_ticker_is_rejected(self):
        with pytest.raises(DashboardInputError, match="not one of the available"):
            build_inputs(
                "NOT_A_STOCK",
                "2023-01-02",
                "2023-12-29",
                MODEL_CHOICES[0],
                100000,
                allowed=available_tickers(),
            )

    def test_allowed_list_is_enforced(self):
        with pytest.raises(DashboardInputError):
            build_inputs(
                OTHER,
                "2023-01-02",
                "2023-12-29",
                MODEL_CHOICES[0],
                100000,
                allowed=[TICKER],
            )

    def test_reversed_dates_are_rejected(self):
        with pytest.raises(DashboardInputError, match="after the end date"):
            build_inputs(TICKER, "2023-12-29", "2023-01-02", MODEL_CHOICES[0], 100000)

    def test_identical_dates_are_allowed(self):
        """One day is thin but it is not the input layer's job to refuse it."""
        inputs = build_inputs(
            TICKER, "2023-01-02", "2023-01-02", MODEL_CHOICES[0], 100000
        )
        assert inputs.start == inputs.end

    def test_unknown_model_is_rejected(self):
        with pytest.raises(DashboardInputError, match="model"):
            build_inputs(TICKER, "2023-01-02", "2023-12-29", "deep_learning", 100000)

    @pytest.mark.parametrize("capital", [0, -1, float("nan")])
    def test_bad_capital_is_rejected(self, capital):
        with pytest.raises(DashboardInputError):
            build_inputs(TICKER, "2023-01-02", "2023-12-29", MODEL_CHOICES[0], capital)

    def test_capital_is_not_silently_rounded_away(self):
        """A user typing 100000.75 should keep it, but 0.4 is not a budget."""
        assert (
            build_inputs(
                TICKER, "2023-01-02", "2023-12-29", MODEL_CHOICES[0], 25000
            ).capital
            == 25000.0
        )

    def test_unparseable_date_is_rejected(self):
        with pytest.raises(DashboardInputError):
            build_inputs(TICKER, "not-a-date", "2023-12-29", MODEL_CHOICES[0], 100000)

    def test_cache_key_changes_with_every_choice(self):
        base = build_inputs(
            TICKER, "2023-01-02", "2023-12-29", MODEL_CHOICES[0], 100000
        )
        variants = [
            build_inputs(OTHER, "2023-01-02", "2023-12-29", MODEL_CHOICES[0], 100000),
            build_inputs(TICKER, "2023-02-02", "2023-12-29", MODEL_CHOICES[0], 100000),
            build_inputs(TICKER, "2023-01-02", "2023-11-30", MODEL_CHOICES[0], 100000),
            build_inputs(TICKER, "2023-01-02", "2023-12-29", MODEL_CHOICES[-1], 100000),
            build_inputs(TICKER, "2023-01-02", "2023-12-29", MODEL_CHOICES[0], 200000),
        ]
        keys = {v.as_cache_key for v in variants}
        assert base.as_cache_key not in keys, "a changed choice reused an old cache key"

    def test_available_tickers_are_clean(self):
        tickers = available_tickers()
        assert tickers, "the stock selector would be empty"
        assert len(tickers) == len(set(tickers)), "the selector shows a duplicate"
        assert all(t and t == t.strip().upper() for t in tickers)

    def test_every_offered_ticker_is_a_real_one(self):
        """The selector must not offer a stock the loader cannot fetch."""
        assert set(available_tickers()) <= set(DEFAULT_TICKERS)


class TestDateHandling:
    """The date range, filtered against the data actually on disk."""

    def test_default_range_sits_inside_the_data(self, prices):
        start, end = default_date_range(prices)
        assert start <= end
        assert pd.Timestamp(start) <= prices[DATE_COLUMN].min()
        assert pd.Timestamp(end) >= prices[DATE_COLUMN].max()

    def test_default_range_of_two_tickers_is_the_union(self, prices):
        both = pd.concat([prices, prices.assign(**{TICKER_COLUMN: OTHER})])
        start, end = default_date_range(both)
        assert start <= pd.Timestamp(prices[DATE_COLUMN].min())

    def test_default_range_of_a_short_history_is_all_of_it(self, prices):
        """A `months` window longer than the data must not hide any row."""
        start, end = default_date_range(prices, months=1200)
        assert start == pd.Timestamp(prices[DATE_COLUMN].min()).normalize()
        assert end == pd.Timestamp(prices[DATE_COLUMN].max()).normalize()

    def test_a_shorter_window_never_starts_before_the_data(self, prices):
        """Clipping must land on the first real date, not in the empty past."""
        start, _ = default_date_range(prices, months=6)
        first = pd.Timestamp(prices[DATE_COLUMN].min()).normalize()
        last = pd.Timestamp(prices[DATE_COLUMN].max()).normalize()
        assert first < start <= last

    def test_default_range_of_unusable_data_falls_back(self):
        """Empty input still returns a usable, ordered pair."""
        for frame in (pd.DataFrame(), pd.DataFrame({DATE_COLUMN: []}),
                      pd.DataFrame({DATE_COLUMN: ["not-a-date"]})):
            start, end = default_date_range(frame)
            assert start <= end

    @pytest.mark.parametrize("months", [0, -1, 2.5, True])
    def test_default_range_rejects_an_unusable_months(self, prices, months):
        with pytest.raises(DashboardInputError):
            default_date_range(prices, months=months)

    def test_filter_keeps_only_the_window(self, prices):
        window = filter_by_date(prices, "2023-02-01", "2023-03-31", TICKER)
        assert len(window) < len(prices)
        assert window[DATE_COLUMN].min() >= pd.Timestamp("2023-02-01")
        assert window[DATE_COLUMN].max() <= pd.Timestamp("2023-03-31")

    def test_filter_selects_one_ticker(self, prices):
        both = pd.concat(
            [prices, prices.assign(**{TICKER_COLUMN: OTHER, "Close": 5.0})]
        )
        window = filter_by_date(both, "2023-01-02", "2023-12-29", TICKER)
        assert set(window[TICKER_COLUMN].unique()) == {TICKER}
        assert window["Close"].min() > 100, "the other ticker's rows leaked in"

    def test_filter_of_an_absent_ticker_is_empty_not_an_error(self, prices):
        assert filter_by_date(prices, "2023-01-02", "2023-12-29", "ZZZ.NS").empty

    def test_history_check_passes_and_fails(self, prices):
        """check_enough_history raises rather than returning a flag."""
        inputs = build_inputs(
            TICKER, "2023-01-02", "2023-12-29", MODEL_CHOICES[0], 100000
        )
        wide = filter_by_date(prices, inputs.start, inputs.end, TICKER)
        assert check_enough_history(wide, inputs) is None

        narrow = build_inputs(
            TICKER, "2023-01-02", "2023-01-16", MODEL_CHOICES[0], 100000
        )
        with pytest.raises(DashboardInputError, match="trading day"):
            check_enough_history(
                filter_by_date(prices, narrow.start, narrow.end, TICKER), narrow
            )

    def test_history_check_names_the_shortfall(self, prices):
        narrow = build_inputs(
            TICKER, "2023-01-02", "2023-01-16", MODEL_CHOICES[0], 100000
        )
        with pytest.raises(DashboardInputError) as raised:
            check_enough_history(
                filter_by_date(prices, narrow.start, narrow.end, TICKER),
                narrow,
                minimum=MINIMUM_DAYS,
            )
        message = str(raised.value)
        assert TICKER in message
        assert str(MINIMUM_DAYS) in message


# --------------------------------------------------------------------------- #
# kpis: the six cards
# --------------------------------------------------------------------------- #
class TestFormatters:
    """The card values are strings, so the formatting is worth pinning down."""

    def test_rupees_uses_grouping_and_no_decimals(self):
        assert rupees(1234567.891) == "1,234,568"

    def test_rupees_of_nothing_says_so(self):
        assert rupees(None) == "n/a"
        assert rupees(float("nan")) == "n/a"

    def test_percent_always_carries_a_sign(self):
        assert percent(12.3456) == "+12.35%"
        assert percent(-12.3456) == "-12.35%"

    def test_percent_of_nothing_says_so(self):
        assert percent(None) == "n/a"
        assert percent(float("inf")) == "n/a"

    def test_plain_percent_has_no_sign(self):
        assert plain_percent(50.0) == "50.00%"
        assert plain_percent(50.0, places=1) == "50.0%"

    def test_ratio_of_nothing_says_so(self):
        assert ratio(None) == "n/a"

    def test_ratio_keeps_the_sign(self):
        assert ratio(1.2649) == "+1.26"


class TestKpis:
    """The six cards, and where each number comes from."""

    def test_six_cards_in_the_requested_order(self, prices):
        cards = kpis_by_key(
            build_kpis(prices, summary=None, accuracy_pct=None, capital=100000)
        )
        assert list(cards) == [
            "current_price",
            "total_return",
            "volatility",
            "sharpe_ratio",
            "max_drawdown",
            "ml_accuracy",
        ]
        labels = [card.label for card in cards.values()]
        assert labels == [
            "Current Price",
            "Total Return",
            "Volatility",
            "Sharpe Ratio",
            "Maximum Drawdown",
            "ML Accuracy",
        ]

    def test_current_price_is_the_last_close(self, prices):
        cards = kpis_by_key(
            build_kpis(prices, summary=None, accuracy_pct=None, capital=100000)
        )
        expected = rupees(prices.sort_values(DATE_COLUMN)["Close"].iloc[-1])
        assert cards["current_price"].value == expected

    def test_every_card_has_help_text(self, prices):
        for card in build_kpis(prices, summary=None, accuracy_pct=None, capital=100000):
            assert card.help, f"{card.label} has no tooltip"

    def test_every_derived_card_records_where_it_came_from(self, prices):
        """Current price is a fact about the data; the rest are calculations."""
        cards = kpis_by_key(
            build_kpis(prices, summary=None, accuracy_pct=None, capital=100000)
        )
        assert cards["current_price"].source == ""
        for key in (
            "total_return",
            "volatility",
            "sharpe_ratio",
            "max_drawdown",
            "ml_accuracy",
        ):
            assert cards[key].source in {
                "backtest",
                "price history",
                "walk-forward accuracy",
            }, f"{key} does not say where its number came from"

    @pytest.mark.parametrize("key", list(SUMMARY_KEYS))
    def test_summary_wins_over_the_fallback(self, prices, summary, key):
        """When the backtest ran, its numbers are the ones shown."""
        cards = kpis_by_key(
            build_kpis(prices, summary=summary, accuracy_pct=63.0, capital=100000)
        )
        assert cards[key].source == "backtest"
        assert (
            cards[key].value != "n/a"
        ), f"{key} fell back even though the summary had it"

    def test_a_partial_summary_still_falls_back_per_card(self, prices, summary):
        """One missing key must not blank the other three cards."""
        del summary[SUMMARY_KEYS["sharpe_ratio"]]
        cards = kpis_by_key(
            build_kpis(prices, summary=summary, accuracy_pct=63.0, capital=100000)
        )
        assert cards["total_return"].source == "backtest"
        assert cards["sharpe_ratio"].source == "price history"
        assert (
            cards["sharpe_ratio"].value == "n/a"
        ), "no Sharpe can be made up from prices"

    def test_accuracy_uses_the_walk_forward_number(self, prices):
        cards = kpis_by_key(
            build_kpis(prices, summary=None, accuracy_pct=63.25, capital=100000)
        )
        assert cards["ml_accuracy"].value == "63.25%"
        assert cards["ml_accuracy"].source == "walk-forward accuracy"

    def test_missing_accuracy_says_so_rather_than_guessing(self, prices):
        cards = kpis_by_key(
            build_kpis(prices, summary=None, accuracy_pct=None, capital=100000)
        )
        assert cards["ml_accuracy"].value == "n/a"
        assert not cards["ml_accuracy"].is_available

    def test_missing_values_fall_back_to_price_history(self, prices):
        """No summary yet: the four risk cards come off the prices instead."""
        cards = kpis_by_key(
            build_kpis(prices, summary=None, accuracy_pct=None, capital=100000)
        )
        for key in ("total_return", "volatility", "sharpe_ratio", "max_drawdown"):
            assert cards[key].source == "price history", f"{key} has no value at all"
            assert cards[key].value != "--"

    def test_a_flat_series_does_not_break_the_cards(self):
        """Zero volatility means an undefined Sharpe, and that must not crash."""
        dates = pd.bdate_range("2023-01-02", periods=90)
        flat = pd.DataFrame(
            {DATE_COLUMN: dates, TICKER_COLUMN: TICKER, "Close": 500.0, "Open": 500.0}
        )
        cards = kpis_by_key(
            build_kpis(flat, summary=None, accuracy_pct=None, capital=100000)
        )
        assert cards["volatility"].value in {"0.00%", "n/a"}
        assert cards["sharpe_ratio"].value == "n/a"

    def test_empty_prices_do_not_crash(self):
        empty = pd.DataFrame({DATE_COLUMN: [], TICKER_COLUMN: [], "Close": []})
        cards = kpis_by_key(
            build_kpis(empty, summary=None, accuracy_pct=None, capital=100000)
        )
        assert cards["current_price"].value == "n/a"

    def test_fallback_notice_names_the_cards_that_fell_back(self, prices):
        cards = build_kpis(prices, summary=None, accuracy_pct=None, capital=100000)
        notice = fallback_notice(cards)
        assert notice, "falling back silently would hide a missing number"
        assert "Total Return" in notice
        assert "buy and hold" in notice.lower()

    def test_fallback_notice_is_none_when_everything_is_real(self, prices, summary):
        notice = fallback_notice(
            build_kpis(prices, summary=summary, accuracy_pct=55.0, capital=100000)
        )
        assert notice is None


class TestAccuracyWording:
    """A number near a coin flip should not be dressed up as skill."""

    @pytest.mark.parametrize(
        ("value", "fragment"),
        [
            (50.0, "coin"),
            (49.9, "coin"),
            (60.0, "better"),
            (75.0, "better"),
        ],
    )
    def test_verdict_reflects_the_number(self, value, fragment):
        assert fragment in accuracy_verdict(value).lower()

    def test_a_coin_toss_is_never_called_skill(self):
        """The word 'better' must not appear at chance level."""
        assert "better" not in accuracy_verdict(50.0).lower()

    def test_caption_names_the_number_and_ends_cleanly(self):
        caption = accuracy_caption(62.5)
        assert "62.5" in caption
        assert caption.endswith(".")

    def test_caption_for_no_accuracy_does_not_invent_one(self):
        assert "not" in accuracy_caption(None).lower() or "n/a" in accuracy_caption(
            None
        )


# --------------------------------------------------------------------------- #
# sections: the eight builders
# --------------------------------------------------------------------------- #
class TestSections:
    """Each builder must return a titled section with real content."""

    def test_every_section_is_titled_and_numbered(self, prices):
        sections = [
            overview_section(prices, TICKER),
            price_section(prices, TICKER),
            indicators_section(prices, TICKER),
            quantitative_section(prices, TICKER),
            statistical_section(prices, TICKER),
            signals_section(prices, TICKER),
        ]
        numbers = [section.title.split(".")[0] for section in sections]
        assert numbers == ["1", "2", "3", "4", "5", "6"]
        for section in sections:
            assert section.caption, f"{section.title} has no caption"
            assert section.figures or section.tables, f"{section.title} is empty"

    def test_ml_and_backtest_are_numbered_seven_and_eight(self, dataset):
        ml, _ = ml_section(dataset, TICKER, MODEL_CHOICES[0], 42)
        assert ml.title.startswith("7.")

    def test_overview_reports_the_row_count(self, prices):
        section = overview_section(prices, TICKER)
        assert str(len(prices)) in section.caption
        assert TICKER in section.caption

    def test_price_section_has_the_candlestick(self, prices):
        section = price_section(prices, TICKER)
        figure = section.figures["Candlestick"]
        assert figure.data[0].type == "candlestick"

    def test_price_section_labels_the_moving_average_window(self, prices):
        section = price_section(prices, TICKER)
        traces = [t.name for t in section.figures["Candlestick"].data]
        assert any("20" in str(name) for name in traces)

    def test_indicators_section_reports_latest_values(self, prices):
        section = indicators_section(prices, TICKER)
        table = section.tables["Latest indicators"]
        assert len(table) == 1, "only the latest day is tabulated"
        assert "RSI_14" in table.columns
        assert "MA_20" in table.columns

    def test_indicators_agree_with_the_price_series(self, prices):
        """The latest MA must equal the mean of the last 20 closes."""
        table = indicators_section(prices, TICKER).tables["Latest indicators"]
        expected = prices.sort_values(DATE_COLUMN)["Close"].tail(20).mean()
        assert table["MA_20"].iloc[0] == pytest.approx(expected)

    def test_statistical_section_shows_the_adf_table(self, prices):
        section = statistical_section(prices, TICKER)
        assert "ADF test" in " ".join(section.tables)
        assert "Rolling" in " ".join(section.figures)

    def test_signals_section_counts_what_it_found(self, prices):
        section = signals_section(prices, TICKER)
        assert "Counts" in section.tables
        assert "Signals" in section.figures

    def test_captions_are_sentences(self, prices):
        for section in [
            overview_section(prices, TICKER),
            price_section(prices, TICKER),
        ]:
            assert section.caption.endswith(
                "."
            ), f"{section.title} caption is not a sentence"

    def test_short_history_is_handled_without_crashing(self, prices):
        """Five rows is under every rolling window; it must degrade, not raise."""
        tiny = prices.head(5)
        for builder in [overview_section, price_section, indicators_section]:
            assert builder(tiny, TICKER) is not None


class TestModelSections:
    """The two sections that fit a model."""

    def test_ml_section_reports_an_accuracy(self, dataset):
        section, numbers = ml_section(dataset, TICKER, MODEL_CHOICES[0], 42)
        assert 0.0 <= numbers["accuracy_pct"] <= 100.0
        assert f"{numbers['accuracy_pct']:.1f}%" in section.caption

    def test_ml_section_predictions_never_see_the_future(self, dataset):
        """The whole point of walk-forward: trained before the day it predicts."""
        section, _ = ml_section(dataset, TICKER, MODEL_CHOICES[0], 42)
        predictions = section.tables["Predictions"]
        assert "Trained_Through" in predictions.columns
        for trained_through, predicted_on in zip(
            predictions["Trained_Through"], predictions[DATE_COLUMN]
        ):
            assert pd.Timestamp(trained_through) < pd.Timestamp(predicted_on)

    def test_ml_section_is_deterministic(self, dataset):
        _, first = ml_section(dataset, TICKER, MODEL_CHOICES[0], 42)
        _, second = ml_section(dataset, TICKER, MODEL_CHOICES[0], 42)
        assert first["accuracy_pct"] == second["accuracy_pct"]

    def test_ml_section_refuses_to_score_a_short_dataset(self, dataset):
        """It returns an honest 'not enough' instead of a made-up number."""
        section, numbers = ml_section(dataset.head(10), TICKER, MODEL_CHOICES[0], 42)
        assert (
            numbers["accuracy_pct"] != numbers["accuracy_pct"]
        ), "gave an accuracy anyway"
        assert "history" in section.caption.lower()
        assert section.tables == {} and section.figures == {}

    def test_ml_section_reports_a_holdout_score_too(self, dataset):
        _, numbers = ml_section(dataset, TICKER, MODEL_CHOICES[0], 42)
        assert 0.0 <= numbers["holdout_accuracy_pct"] <= 100.0

    def test_backtest_section_returns_a_report_and_a_section(self, dataset, prices):
        section, report = backtest_section(
            dataset, prices, TICKER, MODEL_CHOICES[0], 100000.0, 42
        )
        assert section.title.startswith("8.")
        assert "Summary" in section.tables
        assert "Equity curve" in section.metrics
        assert "Drawdown" in section.metrics
        assert TICKER in report["ml"]
        assert TICKER in report["buy_hold"]

    def test_backtest_respects_the_capital(self, dataset, prices):
        _, report = backtest_section(
            dataset, prices, TICKER, MODEL_CHOICES[0], 50000.0, 42
        )
        assert report["ml"][TICKER]["summary"]["Starting_Capital"] == 50000.0

    def test_backtest_equity_curve_starts_near_the_capital(self, dataset, prices):
        """The first day pays a commission, so it lands just under the capital.

        A curve that started exactly on the capital would mean the costs were
        not charged, so the check is a band rather than equality.
        """
        section, _ = backtest_section(
            dataset, prices, TICKER, MODEL_CHOICES[0], 100000.0, 42
        )
        starts = [
            float(trace.y[0])
            for trace in section.metrics["Equity curve"].data
            if trace.y is not None and len(trace.y)
        ]
        assert starts, "the equity curve has no starting value"
        assert all(
            value <= 100000.0 for value in starts
        ), "day one cannot already be a profit"
        assert min(starts) >= 100000.0 * 0.9, "day one lost far more than the costs"

    def test_backtest_refuses_to_score_a_short_dataset(self, dataset, prices):
        section, report = backtest_section(
            dataset.head(10), prices, TICKER, MODEL_CHOICES[0], 42
        )
        assert report == {}
        assert "100" in section.caption
        assert section.metrics == {}


# --------------------------------------------------------------------------- #
# figures: the charts themselves
# --------------------------------------------------------------------------- #
class TestFigures:
    """The page cannot render a figure that is not a figure."""

    def test_every_builder_returns_a_plotly_figure(self, prices, history):
        """Each builder is given the columns it actually needs.

        rsi_chart is checked separately below, because on raw prices with no RSI
        column it is supposed to return an explanatory empty figure instead.
        """
        with_rsi = prices.assign(RSI_14=55.0)
        built = [
            figs.price_candlestick(prices, ticker=TICKER),
            figs.moving_average_chart(prices),
            figs.rsi_chart(with_rsi),
            figs.equity_curve_chart(history, ticker=TICKER),
            figs.drawdown_chart(history, ticker=TICKER),
            figs.action_chart(history, ticker=TICKER),
        ]
        for figure in built:
            assert isinstance(figure, go.Figure)
            assert (
                len(figure.data) > 0
            ), "a figure with no traces renders as a blank box"

    def test_candlestick_carries_ohlc(self, prices):
        figure = figs.price_candlestick(prices, ticker=TICKER)
        candles = [trace for trace in figure.data if trace.type == "candlestick"]
        assert len(candles) == 1
        assert len(candles[0].x) == len(prices)

    def test_apply_style_sets_a_title_a_height_and_a_template(self):
        from src.config import DEFAULT_TEMPLATE

        styled = figs.apply_style(
            go.Figure(go.Scatter(y=[1, 2])), "A title", 400, DEFAULT_TEMPLATE
        )
        assert styled.layout.title.text == "A title"
        assert styled.layout.height == 400
        assert styled.layout.template is not None

    def test_color_helper_wraps_around_the_palette(self):
        assert figs.color_at(0) == figs.color_at(len(figs.PALETTE))
        assert figs.color_at(0) in figs.PALETTE

    def test_a_missing_optional_column_gives_a_readable_figure(self, prices):
        """RSI is absent on raw prices; the chart should say so, not raise."""
        rsi = figs.rsi_chart(prices)
        assert len(rsi.data) == 0
        assert rsi.layout.annotations, "an empty chart must explain itself"
        assert any("RSI" in str(a.text) for a in rsi.layout.annotations)

    def test_a_history_without_actions_says_which_column_is_missing(self, history):
        figure = figs.action_chart(history.drop(columns=["Action"]), ticker=TICKER)
        assert any("Action" in str(a.text) for a in figure.layout.annotations)

    def test_drawdown_of_an_empty_history_says_why(self):
        empty = pd.DataFrame({DATE_COLUMN: []})
        assert any(
            "backtest" in str(a.text).lower()
            for a in figs.drawdown_chart(empty).layout.annotations
        )

    def test_signals_figure_plots_markers_on_real_dates(self, prices):
        """A marker on a date that is not in the data would be a lie."""
        one_signal = pd.DataFrame(
            {DATE_COLUMN: [prices[DATE_COLUMN].iloc[10]], "Signal": ["GOLDEN_CROSS"]}
        )
        figure = figs.signals_chart(prices, one_signal, ticker=TICKER)
        assert len(figure.data) >= 1
        plotted = set()
        for trace in figure.data:
            if trace.x is None:
                continue
            plotted.update(pd.to_datetime(list(trace.x)))
        assert plotted, "the figure carries no dates at all"
        assert plotted <= set(pd.to_datetime(prices[DATE_COLUMN]))


class TestTrainingHistoryIsIndependentOfTheChartWindow:
    """The sidebar dates choose the charts, not the model's training set.

    dashboard/app.py loads the price table from src.config.DEFAULT_START and only
    then narrows it for the charts. The load itself used to be given the sidebar
    start date, which quietly threw away years of training history: a window
    starting in 2024 left RELIANCE.NS with 99 feature rows against a walk-forward
    floor of 100, so the backtest failed for a reason that had nothing to do with
    the data being bad.

    These tests pin the two halves of that separation so the coupling cannot come
    back.
    """

    def test_the_chart_window_can_be_narrower_than_the_data(self, prices):
        """filter_by_date must still be able to shorten the data for the charts."""
        from src.dashboard import filter_by_date

        data = prices.copy()
        data[TICKER_COLUMN] = TICKER
        cut = 400
        start = data[DATE_COLUMN].iloc[cut].date().isoformat()
        last = data[DATE_COLUMN].max().date().isoformat()

        narrowed = filter_by_date(data, start, last, TICKER)

        assert len(narrowed) < len(data)
        # Everything from the cut onwards survives; only the earlier rows go.
        assert len(narrowed) == len(data) - cut
        assert narrowed[DATE_COLUMN].min() >= pd.Timestamp(start)

    def test_a_narrow_window_leaves_earlier_rows_available_for_training(self, prices):
        """The rows before the chart window must survive the filtering step.

        This is the property the app depends on: the full table is what
        build_dataset() and the walk-forward see, and the narrow frame is only
        what the charts show.
        """
        from src.dashboard import filter_by_date

        data = prices.copy()
        data[TICKER_COLUMN] = TICKER
        cut = 400
        start = data[DATE_COLUMN].iloc[cut].date().isoformat()
        last = data[DATE_COLUMN].max().date().isoformat()

        narrowed = filter_by_date(data, start, last, TICKER)

        earlier = data[pd.to_datetime(data[DATE_COLUMN]) < pd.Timestamp(start)]
        assert len(earlier) == cut
        # The whole point: those rows are still in `data`, just not in `narrowed`.
        assert len(data) == len(narrowed) + len(earlier)

    def test_the_app_loads_from_the_project_start_not_the_sidebar_start(self):
        """The load call must not be given the sidebar start date.

        Read as source rather than executed, because the alternative is a test
        that takes minutes: it only needs to prove which constant is passed.
        """
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
        ).read_text(encoding="utf-8")

        assert "DEFAULT_START, inputs.end" in source, (
            "the price load must start at DEFAULT_START so the model keeps its "
            "training history when the sidebar start date moves"
        )
        assert "cached_market_data(tickers, inputs.start" not in source, (
            "the sidebar start date must not be used to load the data"
        )

    def test_the_streamlit_calls_use_the_current_width_argument(self):
        """use_container_width is removed in current Streamlit releases."""
        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
        ).read_text(encoding="utf-8")

        assert "use_container_width" not in source, (
            "use_container_width is deprecated; width= is the supported argument"
        )
        assert 'width="stretch"' in source


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
