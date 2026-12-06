"""Price ratios and how often they land near target values.

Example:
    df = pd.read_csv("data/raw/TCS_NS_2024-01-01_2024-06-30.csv")
    ratios = compute_ratios(df)
    print(ratio_target_summary(ratios, targets=[1.0], tolerance=0.05))

Targets and tolerance are never hardcoded: pass `targets` (a single list for
every ratio, or one list per ratio) and `tolerance` (a fraction of the target).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_RATIO_TARGETS,
    DEFAULT_RATIO_TOLERANCE,
    RATIO_DEFINITIONS,
    TICKER_COLUMN,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def compute_ratios(
    df: pd.DataFrame,
    ratios: Sequence[str] | None = None,
    definitions: Mapping[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Add the OHLC ratios to a DataFrame.

    Args:
        df: Frame with the OHLCV columns.
        ratios: Ratio names to compute. Defaults to the four ratios in
            src.config.RATIO_DEFINITIONS (Open/Close, Open/Low, High/Low,
            High/Close).
        definitions: Optional ratio definitions as name -> (numerator,
            denominator). Defaults to RATIO_DEFINITIONS.

    Returns:
        A copy of df with one extra column per ratio.

    Raises:
        ValueError: If a ratio name is unknown or a column is missing.
    """
    definitions = dict(definitions or RATIO_DEFINITIONS)
    names = list(ratios) if ratios is not None else list(RATIO_DEFINITIONS)

    unknown = [name for name in names if name not in definitions]
    if unknown:
        raise ValueError(
            f"Unknown ratio(s): {', '.join(unknown)}. "
            f"Available: {', '.join(definitions)}"
        )

    result = df.copy()
    for name in names:
        numerator_column, denominator_column = definitions[name]
        for column in (numerator_column, denominator_column):
            if column not in result.columns:
                raise ValueError(
                    f"Cannot compute '{name}': column '{column}' is missing."
                )

        numerator = pd.to_numeric(result[numerator_column], errors="coerce")
        # A zero denominator would give infinity, so it becomes a missing value.
        denominator = pd.to_numeric(
            result[denominator_column], errors="coerce"
        ).replace(0, np.nan)
        ratio = numerator / denominator
        invalid = int((~np.isfinite(ratio) & ratio.notna()).sum())
        if invalid:
            logger.warning(
                "Ratio %s: %d row(s) with a zero denominator.", name, invalid
            )

        result[name] = ratio.replace([np.inf, -np.inf], np.nan)

    logger.debug("Computed ratios: %s", ", ".join(names))
    return result


def resolve_targets(
    ratios: Sequence[str],
    targets: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
) -> dict[str, list[float]]:
    """Work out which target values to use for each ratio.

    Args:
        ratios: The ratio names that will be analysed.
        targets: None to use src.config.DEFAULT_RATIO_TARGETS, a single list to
            apply the same targets to every ratio, or a dictionary with one
            list per ratio.

    Returns:
        A dictionary of ratio name -> list of target values.

    Raises:
        ValueError: If a target value is not a number.
    """
    if targets is None:
        resolved = {
            ratio: list(DEFAULT_RATIO_TARGETS.get(ratio, [1.0])) for ratio in ratios
        }
    elif isinstance(targets, Mapping):
        resolved = {
            ratio: list(targets.get(ratio, DEFAULT_RATIO_TARGETS.get(ratio, [1.0])))
            for ratio in ratios
        }
    else:
        shared = list(targets)
        resolved = {ratio: list(shared) for ratio in ratios}

    for ratio, values in resolved.items():
        if not values:
            raise ValueError(f"No target values given for ratio '{ratio}'.")
        for value in values:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(
                    f"Target values must be numbers, got {value!r} for ratio '{ratio}'."
                )
    return {
        ratio: [float(value) for value in values] for ratio, values in resolved.items()
    }


def is_close_to(
    values: pd.Series, target: float, tolerance: float = DEFAULT_RATIO_TOLERANCE
) -> pd.Series:
    """Return True where a value is within `tolerance` of the target.

    The tolerance is a fraction of the target, so 0.05 with a target of 1.0
    matches every value between 0.95 and 1.05.

    Args:
        values: The ratio values to test.
        target: The target value.
        tolerance: Allowed distance from the target, as a fraction.

    Returns:
        A boolean Series aligned with `values`.
    """
    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative.")
    limit = tolerance * abs(target)
    return (values - target).abs() <= limit


def count_target_hits(
    values: pd.Series,
    target: float,
    tolerance: float = DEFAULT_RATIO_TOLERANCE,
) -> dict[str, float]:
    """Count how often a ratio is close to one target value.

    Args:
        values: The ratio values to test (missing values are ignored).
        target: The target value.
        tolerance: Allowed distance from the target, as a fraction.

    Returns:
        A dictionary with the target, tolerance, hit count, number of usable
        observations and the frequency in percent.
    """
    usable = values.dropna()
    hits = int(is_close_to(usable, target, tolerance).sum())
    observations = int(len(usable))
    frequency = round(hits / observations * 100, 2) if observations else 0.0
    return {
        "Target": float(target),
        "Tolerance": float(tolerance),
        "Hits": hits,
        "Observations": observations,
        "Frequency_%": frequency,
    }


def ratio_target_summary(
    ratios_df: pd.DataFrame,
    ratios: Sequence[str] | None = None,
    targets: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    tolerance: float = DEFAULT_RATIO_TOLERANCE,
) -> pd.DataFrame:
    """Build the "how often is each ratio near its target" table.

    Args:
        ratios_df: Frame produced by compute_ratios().
        ratios: Ratio names to report. Defaults to every ratio column found.
        targets: Targets to test, see resolve_targets().
        tolerance: Allowed distance from a target, as a fraction.

    Returns:
        A long table with the columns Ratio, Target, Tolerance, Hits,
        Observations and Frequency_% (plus Ticker when available).
    """
    names = [
        name for name in (ratios or RATIO_DEFINITIONS) if name in ratios_df.columns
    ]
    if not names:
        raise ValueError(
            "No ratio columns found. Run compute_ratios() on the data first."
        )

    resolved = resolve_targets(names, targets)
    rows: list[dict] = []

    for name in names:
        for target in resolved[name]:
            row: dict = {
                "Ratio": name,
                **count_target_hits(ratios_df[name], target, tolerance),
            }
            if TICKER_COLUMN in ratios_df.columns:
                row[TICKER_COLUMN] = ratios_df[TICKER_COLUMN].iloc[0]
            rows.append(row)

    summary = pd.DataFrame(rows)
    if TICKER_COLUMN in summary.columns:
        summary = summary[[TICKER_COLUMN, "Ratio", *target_hits_columns()]]
    logger.info("Target summary built for %d ratio/target pair(s).", len(summary))
    return summary.reset_index(drop=True)


def target_hits_columns() -> list[str]:
    """The columns produced by count_target_hits()."""
    return ["Target", "Tolerance", "Hits", "Observations", "Frequency_%"]


def ratio_distribution_table(
    ratios_df: pd.DataFrame,
    ratios: Sequence[str] | None = None,
    bins: int = 20,
) -> pd.DataFrame:
    """Describe how each ratio is spread out over its value range.

    Args:
        ratios_df: Frame produced by compute_ratios().
        ratios: Ratio names to describe. Defaults to every ratio column found.
        bins: Number of histogram bins.

    Returns:
        A long table with Ratio, Bin_Start, Bin_End, Count, Frequency_%
        (plus Ticker when available).
    """
    if bins < 1:
        raise ValueError("bins must be at least 1.")

    names = [
        name for name in (ratios or RATIO_DEFINITIONS) if name in ratios_df.columns
    ]
    if not names:
        raise ValueError(
            "No ratio columns found. Run compute_ratios() on the data first."
        )

    has_ticker = TICKER_COLUMN in ratios_df.columns
    ticker = str(ratios_df[TICKER_COLUMN].iloc[0]) if has_ticker else None
    rows: list[dict] = []

    for name in names:
        usable = ratios_df[name].dropna()
        if usable.empty:
            logger.warning("Ratio %s has no values, skipping its distribution.", name)
            continue
        counts, edges = np.histogram(usable.to_numpy(), bins=bins)
        total = int(counts.sum())
        for index, count in enumerate(counts):
            row = {
                "Ratio": name,
                "Bin_Start": round(float(edges[index]), 4),
                "Bin_End": round(float(edges[index + 1]), 4),
                "Count": int(count),
                "Frequency_%": round(count / total * 100, 2) if total else 0.0,
            }
            if ticker is not None:
                row[TICKER_COLUMN] = ticker
            rows.append(row)

    distribution = pd.DataFrame(rows)
    if ticker is not None:
        distribution = distribution[
            [TICKER_COLUMN, "Ratio", "Bin_Start", "Bin_End", "Count", "Frequency_%"]
        ]
    logger.debug("Distribution table built for %d ratio(s).", len(names))
    return distribution.reset_index(drop=True)


def frequency_column_name(ratio: str, target: float) -> str:
    """Build a column name such as "Open/Close~1.0 (freq %)" for summary tables."""
    return f"{ratio}~{target:g} (freq %)"


__all__ = [
    "compute_ratios",
    "count_target_hits",
    "frequency_column_name",
    "is_close_to",
    "ratio_distribution_table",
    "ratio_target_summary",
    "resolve_targets",
]
