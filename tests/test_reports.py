"""Unit tests for the summary tables, statistics and the full analysis run."""

import pandas as pd
import pytest

from src.analysis.reports import (
    build_analysis_frame,
    build_descriptive_stats,
    build_performance_summary,
    build_ratio_distributions,
    build_ratio_summary,
    build_summary_table,
    enrich_frame,
    run_analysis,
)
from src.config import (
    CUMULATIVE_RETURN_COLUMN,
    DAILY_RETURN_COLUMN,
    DRAWDOWN_COLUMN,
    RATIO_DEFINITIONS,
    TICKER_COLUMN,
)

PRICES = {
    "TCS.NS": [100.0, 110.0, 99.0, 120.0, 96.0, 130.0],
    "INFY.NS": [200.0, 198.0, 205.0, 210.0, 209.0, 215.0],
}


def make_market_df():
    """Build a small two ticker table like the one the downloader produces."""
    frames = []
    for ticker, closes in PRICES.items():
        frames.append(
            pd.DataFrame(
                {
                    "Date": pd.date_range("2024-01-01", periods=len(closes), freq="D"),
                    "Open": [value - 1 for value in closes],
                    "High": [value + 2 for value in closes],
                    "Low": [value - 2 for value in closes],
                    "Close": closes,
                    "Volume": [1000] * len(closes),
                    TICKER_COLUMN: ticker,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def market_df():
    return make_market_df()


@pytest.fixture
def analysis_frame(market_df):
    return build_analysis_frame(market_df)


# ---------------------------------------------------------------------------
# enrich_frame / build_analysis_frame
# ---------------------------------------------------------------------------


def test_enrich_frame_adds_ratios_returns_and_drawdown(market_df):
    result = enrich_frame(market_df[market_df[TICKER_COLUMN] == "TCS.NS"])
    for column in [
        *RATIO_DEFINITIONS,
        DAILY_RETURN_COLUMN,
        CUMULATIVE_RETURN_COLUMN,
        DRAWDOWN_COLUMN,
    ]:
        assert column in result.columns
    assert len(result) == len(PRICES["TCS.NS"])


def test_build_analysis_frame_covers_every_ticker(analysis_frame, market_df):
    assert sorted(analysis_frame[TICKER_COLUMN].unique()) == ["INFY.NS", "TCS.NS"]
    assert len(analysis_frame) == len(market_df)
    assert analysis_frame["Cumulative_Return_%"].notna().all()


def test_build_analysis_frame_accepts_a_ratio_subset(market_df):
    result = build_analysis_frame(market_df, ratios=["High/Low"])
    assert "High/Low" in result.columns
    assert "Open/Close" not in result.columns


def test_build_analysis_frame_needs_the_price_columns(market_df):
    with pytest.raises(ValueError, match="missing column"):
        build_analysis_frame(market_df.drop(columns=["Volume"]))


# ---------------------------------------------------------------------------
# Performance and ratio summaries
# ---------------------------------------------------------------------------


def test_performance_summary_has_one_row_per_ticker(analysis_frame):
    summary = build_performance_summary(analysis_frame)
    assert len(summary) == 2
    assert sorted(summary[TICKER_COLUMN]) == ["INFY.NS", "TCS.NS"]
    assert summary.set_index(TICKER_COLUMN).loc[
        "TCS.NS", "Cumulative_Return_%"
    ] == pytest.approx(30.0)
    assert summary.set_index(TICKER_COLUMN).loc[
        "INFY.NS", "Cumulative_Return_%"
    ] == pytest.approx(7.5)


def test_ratio_summary_is_long_format(analysis_frame):
    summary = build_ratio_summary(analysis_frame, targets=[1.0], tolerance=0.05)
    assert len(summary) == 2 * len(RATIO_DEFINITIONS)
    assert list(summary.columns) == [
        TICKER_COLUMN,
        "Ratio",
        "Target",
        "Tolerance",
        "Hits",
        "Observations",
        "Frequency_%",
    ]
    assert set(summary["Ratio"]) == set(RATIO_DEFINITIONS)


def test_ratio_summary_accepts_per_ratio_targets(analysis_frame):
    summary = build_ratio_summary(analysis_frame, targets={"Open/Close": [0.5, 1.0]})
    assert len(summary) == 2 * (len(RATIO_DEFINITIONS) - 1) + 2 * 2


def test_summary_table_merges_metrics_and_frequencies(analysis_frame):
    performance = build_performance_summary(analysis_frame)
    ratios = build_ratio_summary(analysis_frame, targets=[1.0])
    table = build_summary_table(performance, ratios)

    assert len(table) == 2
    assert "Max_Drawdown_%" in table.columns
    for ratio in RATIO_DEFINITIONS:
        assert f"{ratio}~1 (freq %)" in table.columns
    assert table.set_index(TICKER_COLUMN).loc[
        "TCS.NS", "Max_Drawdown_%"
    ] == pytest.approx(-20.0)


def test_summary_table_has_one_frequency_column_per_target(analysis_frame):
    performance = build_performance_summary(analysis_frame)
    ratios = build_ratio_summary(analysis_frame, targets=[1.0, 1.05])
    table = build_summary_table(performance, ratios)
    assert "Open/Close~1 (freq %)" in table.columns
    assert "Open/Close~1.05 (freq %)" in table.columns


# ---------------------------------------------------------------------------
# Descriptive statistics and distributions
# ---------------------------------------------------------------------------


def test_descriptive_stats_for_one_ticker(market_df):
    stats = build_descriptive_stats(
        enrich_frame(market_df[market_df[TICKER_COLUMN] == "TCS.NS"])
    )
    assert stats.index.name == "Column"
    for row in ["Open", "Close", "Open/Close", DAILY_RETURN_COLUMN]:
        assert row in stats.index
    for column in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]:
        assert column in stats.columns
    assert stats.loc["Close", "mean"] == pytest.approx(109.1666, abs=1e-3)


def test_descriptive_stats_index_by_ticker_when_several(analysis_frame):
    stats = build_descriptive_stats(analysis_frame)
    assert list(stats.index.names) == [TICKER_COLUMN, "Column"]
    assert stats.loc[("TCS.NS", "Close"), "max"] == pytest.approx(130.0)
    assert stats.loc[("INFY.NS", "Close"), "min"] == pytest.approx(198.0)


def test_descriptive_stats_accept_a_column_subset(analysis_frame):
    stats = build_descriptive_stats(analysis_frame, columns=["Close"])
    assert list(stats.index.names) == [TICKER_COLUMN, "Column"]
    assert set(stats.index.get_level_values("Column")) == {"Close"}


def test_descriptive_stats_reject_unknown_columns(analysis_frame):
    with pytest.raises(ValueError, match="Unknown column"):
        build_descriptive_stats(analysis_frame, columns=["NotAColumn"])


def test_ratio_distributions_cover_every_ratio_and_ticker(analysis_frame):
    distributions = build_ratio_distributions(analysis_frame, bins=4)
    assert len(distributions) == 2 * len(RATIO_DEFINITIONS) * 4
    assert set(distributions.columns) == {
        TICKER_COLUMN,
        "Ratio",
        "Bin_Start",
        "Bin_End",
        "Count",
        "Frequency_%",
    }
    for (_, _), group in distributions.groupby([TICKER_COLUMN, "Ratio"]):
        assert group["Count"].sum() == len(PRICES["TCS.NS"])
        assert group["Frequency_%"].sum() == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# run_analysis
# ---------------------------------------------------------------------------


def test_run_analysis_returns_every_table(tmp_path, market_df):
    results = run_analysis(
        market_df,
        targets=[1.0],
        tolerance=0.05,
        output_dir=tmp_path / "reports",
        data_dir=tmp_path / "processed",
        bins=5,
    )

    assert set(results) == {
        "analysis_frame",
        "performance_summary",
        "ratio_targets",
        "summary_table",
        "descriptive_stats",
        "distributions",
        "files",
    }
    assert len(results["summary_table"]) == 2
    assert len(results["ratio_targets"]) == 2 * len(RATIO_DEFINITIONS)
    assert len(results["performance_summary"]) == 2

    written = {path.name for path in results["files"]}
    assert written == {
        "summary_table.csv",
        "performance_summary.csv",
        "ratio_targets.csv",
        "descriptive_stats.csv",
        "ratio_distributions.csv",
        "analysis_frame.csv",
        "TCS_NS_ratios.png",
        "INFY_NS_ratios.png",
    }
    for path in results["files"]:
        assert path.exists()
        assert path.stat().st_size > 0


def test_run_analysis_can_skip_files(tmp_path, market_df):
    results = run_analysis(
        market_df,
        targets=[1.0],
        output_dir=tmp_path,
        data_dir=tmp_path,
        save_tables=False,
        make_plots=False,
    )
    assert results["files"] == []
    assert list(tmp_path.iterdir()) == []


def test_run_analysis_uses_the_given_tolerance(analysis_frame, market_df):
    results = run_analysis(
        market_df,
        targets=[1.0],
        tolerance=0.5,
        output_dir=None,
        data_dir=None,
        save_tables=False,
        make_plots=False,
    )
    assert results["ratio_targets"]["Tolerance"].unique().tolist() == [0.5]
    assert (results["ratio_targets"]["Frequency_%"] == 100.0).all()


def test_run_analysis_reports_a_finite_drawdown(market_df):
    results = run_analysis(
        market_df,
        output_dir=None,
        data_dir=None,
        save_tables=False,
        make_plots=False,
    )
    summary = results["performance_summary"].set_index(TICKER_COLUMN)
    assert summary.loc["TCS.NS", "Max_Drawdown_%"] == pytest.approx(-20.0)
    # INFY closes are 200, 198, 205, 210, 209, 215: the deepest fall is day 2.
    assert summary.loc["INFY.NS", "Max_Drawdown_%"] == pytest.approx(-1.0)
