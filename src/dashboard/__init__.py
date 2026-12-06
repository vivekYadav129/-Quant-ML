"""Dashboard building blocks, all free of Streamlit.

Phase 9 puts the project's earlier phases on one page. The presentation lives in
`dashboard/app.py`; everything here is plain pandas and Plotly so the same code
the page runs can be tested by the suite.

Three modules, in the order a page is built:

* `inputs`: the sidebar choices, validated.
* `kpis`: the six cards across the top.
* `sections` and `figures`: the eight sections and the charts they draw.
"""

from .inputs import (
    MINIMUM_BACKTEST_DAYS,
    MINIMUM_DAYS,
    MODEL_CHOICES,
    MODEL_LABELS,
    DashboardInputError,
    DashboardInputs,
    available_tickers,
    build_inputs,
    check_enough_history,
    default_date_range,
    filter_by_date,
)
from .kpis import (
    Kpi,
    accuracy_caption,
    accuracy_verdict,
    build_kpis,
    fallback_notice,
    kpis_by_key,
    percent,
    plain_percent,
    ratio,
    rupees,
)
from .sections import (
    Section,
    backtest_section,
    indicators_section,
    ml_section,
    overview_section,
    price_section,
    quantitative_section,
    signals_section,
    statistical_section,
)

__all__ = [
    "MINIMUM_BACKTEST_DAYS",
    "MINIMUM_DAYS",
    "MODEL_CHOICES",
    "MODEL_LABELS",
    "DashboardInputError",
    "DashboardInputs",
    "Kpi",
    "Section",
    "accuracy_caption",
    "accuracy_verdict",
    "available_tickers",
    "backtest_section",
    "build_inputs",
    "build_kpis",
    "check_enough_history",
    "default_date_range",
    "fallback_notice",
    "filter_by_date",
    "indicators_section",
    "kpis_by_key",
    "ml_section",
    "overview_section",
    "percent",
    "plain_percent",
    "price_section",
    "quantitative_section",
    "ratio",
    "rupees",
    "signals_section",
    "statistical_section",
]
