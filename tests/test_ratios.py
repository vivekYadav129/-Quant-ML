"""Unit tests for the price ratios and the target frequency calculations."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import ratios as ratios_module
from src.analysis.ratios import (
    compute_ratios,
    count_target_hits,
    frequency_column_name,
    is_close_to,
    ratio_distribution_table,
    ratio_target_summary,
    resolve_targets,
)
from src.config import DEFAULT_RATIO_TOLERANCE, RATIO_DEFINITIONS


def make_frame(rows):
    """Build a small OHLCV frame with one row per given close price."""
    return pd.DataFrame(
        [
            {
                "Date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
                "Open": close,
                "High": close + 2,
                "Low": close - 2,
                "Close": close + 1,
                "Volume": 1000 + index,
                "Ticker": "TCS.NS",
            }
            for index, close in enumerate(rows)
        ]
    )


# ---------------------------------------------------------------------------
# compute_ratios
# ---------------------------------------------------------------------------


def test_compute_ratios_adds_the_four_configured_ratios():
    df = compute_ratios(make_frame([100.0, 200.0]))
    assert set(RATIO_DEFINITIONS).issubset(df.columns)
    # The helper row has Open=100, High=102, Low=98 and Close=101.
    assert df["Open/Close"].iloc[0] == pytest.approx(100 / 101)
    assert df["High/Close"].iloc[0] == pytest.approx(102 / 101)
    assert df["Open/Low"].iloc[0] == pytest.approx(100 / 98)
    assert df["High/Low"].iloc[0] == pytest.approx(102 / 98)


def test_compute_ratios_accepts_a_subset_of_ratios():
    df = compute_ratios(make_frame([100.0]), ratios=["Open/Close"])
    assert list(df.columns)[-1] == "Open/Close"
    assert "High/Low" not in df.columns


def test_compute_ratios_keeps_the_original_data():
    original = make_frame([100.0])
    df = compute_ratios(original)
    assert df["Close"].tolist() == original["Close"].tolist()


def test_compute_ratios_rejects_unknown_ratio():
    with pytest.raises(ValueError, match="Unknown ratio"):
        compute_ratios(make_frame([100.0]), ratios=["Close/Open"])


def test_compute_ratios_rejects_missing_price_column():
    df = make_frame([100.0]).drop(columns=["Low"])
    with pytest.raises(ValueError, match="Low"):
        compute_ratios(df, ratios=["Open/Low"])


def test_compute_ratios_turns_zero_denominator_into_missing_value():
    df = make_frame([100.0])
    df.loc[0, "Low"] = 0.0
    result = compute_ratios(df, ratios=["High/Low"])
    assert np.isnan(result["High/Low"].iloc[0])
    assert not np.isinf(result["High/Low"]).any()


def test_compute_ratios_supports_custom_definitions():
    df = compute_ratios(
        make_frame([100.0]),
        ratios=["Close/Open"],
        definitions={"Close/Open": ("Close", "Open")},
    )
    assert df["Close/Open"].iloc[0] == pytest.approx(101 / 100)


# ---------------------------------------------------------------------------
# resolve_targets
# ---------------------------------------------------------------------------


def test_resolve_targets_uses_config_defaults():
    assert resolve_targets(["Open/Close"]) == {"Open/Close": [1.0]}


def test_resolve_targets_applies_one_list_to_every_ratio():
    assert resolve_targets(["Open/Close", "High/Low"], [1.0, 1.05]) == {
        "Open/Close": [1.0, 1.05],
        "High/Low": [1.0, 1.05],
    }


def test_resolve_targets_accepts_one_list_per_ratio():
    targets = {"Open/Close": [1.0], "High/Low": [1.1, 1.2]}
    assert resolve_targets(["Open/Close", "High/Low"], targets) == targets


def test_resolve_targets_falls_back_to_defaults_for_missing_ratios():
    resolved = resolve_targets(["Open/Close", "High/Low"], {"Open/Close": [0.99]})
    assert resolved["Open/Close"] == [0.99]
    assert resolved["High/Low"] == [1.0]


@pytest.mark.parametrize("bad_targets", [[], {"Open/Close": []}, ["close"], ["1.0"]])
def test_resolve_targets_rejects_bad_targets(bad_targets):
    with pytest.raises(ValueError):
        resolve_targets(["Open/Close"], bad_targets)


# ---------------------------------------------------------------------------
# is_close_to and count_target_hits
# ---------------------------------------------------------------------------


def test_is_close_to_uses_the_tolerance_as_a_fraction_of_the_target():
    values = pd.Series([0.94, 0.96, 1.0, 1.04, 1.06])
    hits = is_close_to(values, 1.0, tolerance=0.05)
    assert hits.tolist() == [False, True, True, True, False]


def test_is_close_to_with_zero_tolerance_matches_exactly():
    values = pd.Series([0.99, 1.0])
    assert is_close_to(values, 1.0, tolerance=0.0).tolist() == [False, True]


def test_is_close_to_rejects_negative_tolerance():
    with pytest.raises(ValueError, match="negative"):
        is_close_to(pd.Series([1.0]), 1.0, tolerance=-0.1)


def test_count_target_hits_reports_counts_and_frequency():
    values = pd.Series([0.96, 1.0, 1.04, 1.5])
    result = count_target_hits(values, 1.0, tolerance=0.05)
    assert result["Target"] == 1.0
    assert result["Hits"] == 3
    assert result["Observations"] == 4
    assert result["Frequency_%"] == 75.0


def test_count_target_hits_ignores_missing_values():
    values = pd.Series([1.0, np.nan, 0.5])
    result = count_target_hits(values, 1.0, tolerance=0.05)
    assert result["Hits"] == 1
    assert result["Observations"] == 2


def test_count_target_hits_handles_only_missing_values():
    result = count_target_hits(pd.Series([np.nan, np.nan]), 1.0)
    assert result["Hits"] == 0
    assert result["Frequency_%"] == 0.0


# ---------------------------------------------------------------------------
# ratio_target_summary
# ---------------------------------------------------------------------------


def test_ratio_target_summary_has_one_row_per_ratio_and_target():
    df = compute_ratios(make_frame([100.0, 101.0, 102.0]))
    summary = ratio_target_summary(df, targets=[0.5, 1.0], tolerance=0.05)

    assert len(summary) == 4 * 2
    assert set(summary["Ratio"]) == set(RATIO_DEFINITIONS)
    assert list(summary.columns) == [
        "Ticker",
        "Ratio",
        "Target",
        "Tolerance",
        "Hits",
        "Observations",
        "Frequency_%",
    ]
    assert summary["Tolerance"].unique().tolist() == [0.05]


def test_ratio_target_summary_marks_the_ticker_when_present():
    df = compute_ratios(make_frame([100.0]))
    df["Ticker"] = "INFY.NS"
    summary = ratio_target_summary(df, targets=[1.0])
    assert summary["Ticker"].unique().tolist() == ["INFY.NS"]


def test_ratio_target_summary_without_ticker_column():
    df = compute_ratios(make_frame([100.0])).drop(columns=["Ticker"])
    summary = ratio_target_summary(df, targets=[1.0])
    assert "Ticker" not in summary.columns
    assert len(summary) == 4


def test_ratio_target_summary_needs_ratio_columns():
    with pytest.raises(ValueError, match="compute_ratios"):
        ratio_target_summary(make_frame([100.0]), targets=[1.0])


def test_ratio_target_summary_accepts_per_ratio_targets():
    df = compute_ratios(make_frame([100.0]))
    summary = ratio_target_summary(df, targets={"Open/Close": [0.99, 1.01]})
    assert summary[summary["Ratio"] == "Open/Close"]["Target"].tolist() == [0.99, 1.01]
    assert len(summary) == 5


def test_default_tolerance_is_used_when_none_is_given():
    df = compute_ratios(make_frame([100.0]))
    summary = ratio_target_summary(df, ratios=["Open/Close"])
    assert summary["Tolerance"].iloc[0] == DEFAULT_RATIO_TOLERANCE


# ---------------------------------------------------------------------------
# ratio_distribution_table
# ---------------------------------------------------------------------------


def test_ratio_distribution_counts_add_up_to_the_number_of_values():
    values = list(np.linspace(0.9, 1.1, 37))
    df = compute_ratios(make_frame(values))
    distribution = ratio_distribution_table(df, ratios=["Open/Close"], bins=10)

    assert distribution["Count"].sum() == 37
    assert distribution["Frequency_%"].sum() == pytest.approx(100.0)
    assert distribution["Bin_Start"].is_monotonic_increasing
    assert distribution["Bin_Start"].iloc[0] == pytest.approx(
        df["Open/Close"].min(), abs=1e-3
    )
    assert distribution["Bin_End"].iloc[-1] == pytest.approx(
        df["Open/Close"].max(), abs=1e-3
    )


def test_ratio_distribution_has_one_row_per_ratio_and_bin():
    df = compute_ratios(make_frame([100.0, 101.0]))
    distribution = ratio_distribution_table(df, bins=4)
    assert len(distribution) == 4 * 4
    assert distribution["Ticker"].unique().tolist() == ["TCS.NS"]


def test_ratio_distribution_skips_ratios_without_values():
    df = compute_ratios(make_frame([100.0]))
    df["High/Low"] = np.nan
    distribution = ratio_distribution_table(df, bins=3)
    assert "High/Low" not in distribution["Ratio"].tolist()


def test_ratio_distribution_rejects_bad_bin_count():
    df = compute_ratios(make_frame([100.0]))
    with pytest.raises(ValueError, match="bins"):
        ratio_distribution_table(df, bins=0)


def test_frequency_column_name_is_readable_and_csv_safe():
    assert frequency_column_name("Open/Close", 1.0) == "Open/Close~1 (freq %)"
    assert "/" in frequency_column_name("High/Low", 0.5)


def test_module_exposes_the_documented_helpers():
    for name in ("compute_ratios", "ratio_target_summary", "ratio_distribution_table"):
        assert name in ratios_module.__all__
