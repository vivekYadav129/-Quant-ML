"""Summary tables, descriptive statistics and distributions.

`run_analysis()` is the one function that does the whole Phase 3 job for any
number of tickers and returns every table it produced.

    from src.analysis.reports import run_analysis
    from src.data.loader import load_market_data

    data = load_market_data(["TCS.NS"], start="2024-01-01", end="2024-06-30")
    results = run_analysis(data)
    print(results["summary_table"])
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from src.analysis.performance import add_drawdown, add_returns, compute_return_metrics
from src.analysis.plots import plot_ratio_histograms
from src.analysis.ratios import (
    compute_ratios,
    frequency_column_name,
    ratio_distribution_table,
    ratio_target_summary,
    resolve_targets,
)
from src.config import (
    DATE_COLUMN,
    DEFAULT_RATIO_TOLERANCE,
    OHLCV_COLUMNS,
    PROCESSED_DATA_DIR,
    RATIO_DEFINITIONS,
    RATIO_HISTOGRAM_BINS,
    REPORTS_DIR,
    TICKER_COLUMN,
)
from src.data.loader import split_by_ticker
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [DATE_COLUMN, *OHLCV_COLUMNS]


def enrich_frame(
    df: pd.DataFrame,
    ratios: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Add the ratios and the return columns to one ticker's data.

    Args:
        df: Frame with Date, Open, High, Low, Close and Volume.
        ratios: Ratio names to add. Defaults to the four configured ratios.

    Returns:
        A new frame with the ratio, return and drawdown columns added.
    """
    _check_columns(df)
    enriched = compute_ratios(df, ratios)
    enriched = add_returns(enriched)
    return add_drawdown(enriched)


def build_analysis_frame(
    market_df: pd.DataFrame,
    ratios: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Add ratios and returns for every ticker in the table.

    Args:
        market_df: Combined market data with a Ticker column.
        ratios: Ratio names to add.

    Returns:
        One long table with all tickers, sorted by ticker and date.
    """
    _check_columns(market_df)
    names = list(ratios) if ratios is not None else list(RATIO_DEFINITIONS)

    frames = [
        enrich_frame(group, names) for _, group in split_by_ticker(market_df).items()
    ]
    if not frames:
        raise ValueError("No rows to analyse.")

    analysis_frame = pd.concat(frames, ignore_index=True)
    logger.info(
        "Analysis frame built: %d row(s), %d column(s).",
        len(analysis_frame),
        len(analysis_frame.columns),
    )
    return analysis_frame


def build_performance_summary(analysis_frame: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker with every return metric.

    Args:
        analysis_frame: Table produced by build_analysis_frame().

    Returns:
        A DataFrame with a row per ticker.
    """
    rows = []
    for ticker, group in split_by_ticker(analysis_frame).items():
        rows.append({TICKER_COLUMN: ticker, **compute_return_metrics(group)})
    return pd.DataFrame(rows)


def build_ratio_summary(
    analysis_frame: pd.DataFrame,
    ratios: Sequence[str] | None = None,
    targets: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    tolerance: float = DEFAULT_RATIO_TOLERANCE,
) -> pd.DataFrame:
    """One row per ticker, ratio and target with the hit frequency.

    Args:
        analysis_frame: Table produced by build_analysis_frame().
        ratios: Ratio names to report.
        targets: Target values, see src.analysis.ratios.resolve_targets().
        tolerance: Allowed distance from a target, as a fraction.

    Returns:
        A long table with Ticker, Ratio, Target, Tolerance, Hits, Observations
        and Frequency_%.
    """
    names = list(ratios) if ratios is not None else list(RATIO_DEFINITIONS)
    rows = []
    for _, group in split_by_ticker(analysis_frame).items():
        rows.append(ratio_target_summary(group, names, targets, tolerance))
    if not rows:
        raise ValueError("No rows to summarise.")
    return pd.concat(rows, ignore_index=True)


def build_summary_table(
    performance_summary: pd.DataFrame,
    ratio_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Merge the performance metrics and the ratio frequencies into one table.

    Args:
        performance_summary: Table from build_performance_summary().
        ratio_summary: Table from build_ratio_summary().

    Returns:
        One row per ticker, with an extra "Ratio~Target (freq %)" column for
        every ratio and target pair.
    """
    wide = ratio_summary.pivot(
        index=TICKER_COLUMN,
        columns=["Ratio", "Target"],
        values="Frequency_%",
    )
    wide.columns = [
        frequency_column_name(ratio, target) for ratio, target in wide.columns
    ]
    return performance_summary.merge(wide.reset_index(), on=TICKER_COLUMN, how="left")


def build_descriptive_stats(
    analysis_frame: pd.DataFrame,
    columns: Sequence[str] | None = None,
    percentiles: Sequence[float] = (0.25, 0.5, 0.75),
) -> pd.DataFrame:
    """Count, mean, standard deviation, minimum, quartiles and maximum.

    Args:
        analysis_frame: Table produced by build_analysis_frame().
        columns: Columns to describe. Defaults to the OHLCV columns, the ratio
            columns and the daily return column.
        percentiles: Percentiles to include, given as fractions.

    Returns:
        A table indexed by ticker and column (just column when there is a
        single ticker).
    """
    if columns is None:
        columns = [
            column
            for column in analysis_frame.columns
            if _is_numeric(analysis_frame, column)
        ]

    missing = [column for column in columns if column not in analysis_frame.columns]
    if missing:
        raise ValueError(f"Unknown column(s): {', '.join(missing)}.")
    if not columns:
        raise ValueError("No numeric column to describe.")

    if (
        TICKER_COLUMN in analysis_frame.columns
        and analysis_frame[TICKER_COLUMN].nunique() > 1
    ):
        # describe() gives one row per ticker and a (Column, statistic) column
        # index; stacking the column level gives (Ticker, Column) rows instead.
        stats = analysis_frame.groupby(TICKER_COLUMN)[list(columns)].describe(
            percentiles=list(percentiles)
        )
        stats = stats.stack(0)
        stats.index.names = [TICKER_COLUMN, "Column"]
    else:
        stats = analysis_frame[list(columns)].describe(percentiles=list(percentiles)).T
        stats.index.name = "Column"

    logger.info("Descriptive statistics built for %d column(s).", len(columns))
    return stats.round(4)


def build_ratio_distributions(
    analysis_frame: pd.DataFrame,
    ratios: Sequence[str] | None = None,
    bins: int = RATIO_HISTOGRAM_BINS,
) -> pd.DataFrame:
    """Histogram bins for every ratio of every ticker.

    Args:
        analysis_frame: Table produced by build_analysis_frame().
        ratios: Ratio names to describe.
        bins: Number of bins.

    Returns:
        A long table with Ticker, Ratio, Bin_Start, Bin_End, Count, Frequency_%.
    """
    names = list(ratios) if ratios is not None else list(RATIO_DEFINITIONS)
    rows = []
    for _, group in split_by_ticker(analysis_frame).items():
        rows.append(ratio_distribution_table(group, names, bins))
    if not rows:
        raise ValueError("No rows to summarise.")
    return pd.concat(rows, ignore_index=True)


def run_analysis(
    market_df: pd.DataFrame,
    ratios: Sequence[str] | None = None,
    targets: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    tolerance: float = DEFAULT_RATIO_TOLERANCE,
    bins: int = RATIO_HISTOGRAM_BINS,
    output_dir: str | Path | None = REPORTS_DIR,
    data_dir: str | Path | None = PROCESSED_DATA_DIR,
    save_tables: bool = True,
    make_plots: bool = True,
) -> dict:
    """Run the whole analysis and return every table that was produced.

    Args:
        market_df: Combined market data with Date, OHLCV and Ticker columns.
        ratios: Ratio names to study. Defaults to the four configured ratios.
        targets: Target values to test. Defaults to
            src.config.DEFAULT_RATIO_TARGETS. A single list applies to every
            ratio, a dictionary sets them per ratio.
        tolerance: Allowed distance from a target, as a fraction.
        bins: Number of bins for the distributions and histograms.
        output_dir: Folder for the CSV tables and the PNG charts (reports/).
        data_dir: Folder for the enriched analysis table (data/processed/).
            Set to None to skip writing it.
        save_tables: Write the tables as CSV files.
        make_plots: Draw one histogram chart per ticker.

    Returns:
        A dictionary with the keys analysis_frame, performance_summary,
        ratio_targets, summary_table, descriptive_stats, distributions and
        files.
    """
    names = list(ratios) if ratios is not None else list(RATIO_DEFINITIONS)
    logger.info("Starting analysis for ratio(s): %s", ", ".join(names))

    analysis_frame = build_analysis_frame(market_df, names)
    performance_summary = build_performance_summary(analysis_frame)
    ratio_targets = build_ratio_summary(analysis_frame, names, targets, tolerance)
    summary_table = build_summary_table(performance_summary, ratio_targets)
    descriptive_stats = build_descriptive_stats(analysis_frame)
    distributions = build_ratio_distributions(analysis_frame, names, bins)

    files: list[Path] = []
    if save_tables and output_dir is not None:
        tables = {
            "summary_table": summary_table,
            "performance_summary": performance_summary,
            "ratio_targets": ratio_targets,
            "descriptive_stats": descriptive_stats.reset_index(),
            "ratio_distributions": distributions,
        }
        files.extend(_save_tables(tables, output_dir))
        if data_dir is not None:
            files.append(
                _save_frame(analysis_frame, Path(data_dir), "analysis_frame.csv")
            )

    if make_plots and output_dir is not None:
        files.extend(
            _save_histograms(
                analysis_frame, names, bins, targets, tolerance, output_dir
            )
        )

    logger.info("Analysis finished, %d file(s) written.", len(files))
    return {
        "analysis_frame": analysis_frame,
        "performance_summary": performance_summary,
        "ratio_targets": ratio_targets,
        "summary_table": summary_table,
        "descriptive_stats": descriptive_stats,
        "distributions": distributions,
        "files": files,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_columns(df: pd.DataFrame) -> None:
    """Raise a clear error when the price columns are not there."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            f"The market data is missing column(s): {', '.join(missing)}. "
            "Use src.data.loader.load_market_data() to load it."
        )


def _is_numeric(df: pd.DataFrame, column: str) -> bool:
    """True if a column can be averaged or plotted on a number axis."""
    if column in (DATE_COLUMN, TICKER_COLUMN):
        return False
    return pd.api.types.is_numeric_dtype(df[column])


def _safe_name(text: str) -> str:
    """Turn a ticker into a file name that is safe on every system."""
    return (
        str(text)
        .replace(".", "_")
        .replace("-", "_")
        .replace("^", "IDX_")
        .replace("=", "_")
    )


def _save_frame(df: pd.DataFrame, directory: Path, filename: str) -> Path:
    """Write one table to a CSV file inside the given folder."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    df.to_csv(path, index=False)
    logger.info("Saved %d row(s) to %s", len(df), path)
    return path


def _save_tables(
    tables: Mapping[str, pd.DataFrame], output_dir: str | Path
) -> list[Path]:
    """Write every table of the results to CSV files."""
    directory = Path(output_dir)
    return [_save_frame(df, directory, f"{name}.csv") for name, df in tables.items()]


def _save_histograms(
    analysis_frame: pd.DataFrame,
    ratios: Sequence[str],
    bins: int,
    targets: Sequence[float] | Mapping[str, Sequence[float]] | None,
    tolerance: float,
    output_dir: str | Path,
) -> list[Path]:
    """Draw and save one histogram chart per ticker."""
    directory = Path(output_dir) / "histograms"
    files = []
    for ticker, group in split_by_ticker(analysis_frame).items():
        name = _safe_name(ticker) or "all_tickers"
        path = plot_ratio_histograms(
            group,
            ratios,
            bins=bins,
            targets=targets,
            tolerance=tolerance,
            title=f"{ticker} - ratio distributions",
            output_path=directory / f"{name}_ratios.png",
        )
        if path is not None:
            files.append(path)
    return files


def resolved_targets_for(
    ratios: Sequence[str] | None = None,
    targets: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
) -> dict[str, list[float]]:
    """Convenience wrapper so callers do not need to import ratios.py."""
    return resolve_targets(list(ratios or RATIO_DEFINITIONS), targets)
