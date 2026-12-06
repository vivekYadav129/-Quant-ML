"""Histograms of the price ratios, with the target areas marked."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

# The charts are always written to a file, so no screen window is needed.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    DEFAULT_RATIO_TARGETS,
    DEFAULT_RATIO_TOLERANCE,
    RATIO_DEFINITIONS,
)
from src.utils.logging_config import get_logger  # noqa: E402

logger = get_logger(__name__)


def plot_ratio_histograms(
    ratios_df: pd.DataFrame,
    ratios: Sequence[str] | None = None,
    bins: int = 20,
    targets: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
    tolerance: float = DEFAULT_RATIO_TOLERANCE,
    title: str = "Ratio distributions",
    output_path: str | Path | None = None,
) -> Path | None:
    """Draw one histogram per ratio and save it as a PNG file.

    Args:
        ratios_df: Frame produced by src.analysis.ratios.compute_ratios().
        ratios: Ratio names to plot. Defaults to every ratio column found.
        bins: Number of histogram bins.
        targets: Target values to mark, see
            src.analysis.ratios.resolve_targets().
        tolerance: Width of the marked area around each target, as a fraction.
        title: Title written above the chart.
        output_path: PNG file to write. Nothing is saved when it is None.

    Returns:
        The path that was written, or None when no file was requested.
    """
    from src.analysis.ratios import resolve_targets

    names = [
        name for name in (ratios or RATIO_DEFINITIONS) if name in ratios_df.columns
    ]
    if not names:
        raise ValueError(
            "No ratio columns found. Run compute_ratios() on the data first."
        )

    resolved = resolve_targets(names, targets or DEFAULT_RATIO_TARGETS)
    columns = min(len(names), 2)
    rows = (len(names) + columns - 1) // columns

    figure, axes = plt.subplots(
        rows, columns, figsize=(6 * columns, 3.6 * rows), squeeze=False
    )

    for index, name in enumerate(names):
        axis = axes[index // columns][index % columns]
        values = ratios_df[name].dropna()
        axis.hist(values, bins=bins, color="#4C72B0", edgecolor="white", alpha=0.85)

        for target in resolved[name]:
            limit = tolerance * abs(target)
            axis.axvline(target, color="#C44E52", linestyle="--", linewidth=1.4)
            axis.axvspan(target - limit, target + limit, color="#C44E52", alpha=0.12)
            axis.text(
                target,
                axis.get_ylim()[1] * 0.95,
                f" target {target:g}",
                color="#C44E52",
                fontsize=8,
                rotation=90,
                va="top",
            )

        axis.set_title(name)
        axis.set_xlabel("ratio value")
        axis.set_ylabel("number of days")
        axis.grid(alpha=0.25, linestyle=":")
        if values.empty:
            axis.text(0.5, 0.5, "no values", ha="center", transform=axis.transAxes)

    for empty in range(len(names), rows * columns):
        axes[empty // columns][empty % columns].axis("off")

    figure.suptitle(title)
    figure.tight_layout()

    if output_path is None:
        plt.close(figure)
        logger.debug("Histogram figure created but not saved.")
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)
    logger.info("Saved ratio histograms to %s", path)
    return path
