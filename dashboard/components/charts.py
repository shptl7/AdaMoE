"""
Shared chart pieces for the Home and Results pages: group colors, seed statistics,
and the pruning-cost chart.
"""

import statistics
from collections.abc import Sequence

import plotly.graph_objects as go

from dashboard.components.data_loader import group_label, pruned_pct, pruned_ppl

# One color per group, the same in every chart; groups outside this map share gray.
COLORS = {("full", 0.1): "#2a78d6", ("baseline", 0.0): "#eb6834", ("uniform_drop", 0.1): "#1baf7a",
          ("no_dropout", 0.0): "#eda100", ("full", 0.5): "#e87ba4", ("full", 0.2): "#008300",
          ("uniform_drop", 0.5): "#6250d6", ("no_loss", 0.1): "#e34948"}
GRAY = "#8a8a85"


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample std over seeds; std is 0 for a single seed."""
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(values: Sequence[float], digits: int = 1) -> str:
    """'mean ± std' over seeds, or the bare value for a single seed."""
    m, s = mean_std(values)
    return f"{m:.{digits}f} ± {s:.{digits}f}" if len(values) > 1 else f"{m:.{digits}f}"


def pruning_figure(groups: dict[tuple[str, float], list[dict]], keys: Sequence[tuple[str, float]],
                   ranking: str, mode: str, show_pct: bool, title: str, height: int = 430) -> go.Figure:
    """Cost of removing 0 to 4 experts per MoE layer, one line per group, std over seeds as error bars."""
    value = pruned_pct if show_pct else pruned_ppl
    fig = go.Figure()
    for key in keys:
        stats = [mean_std([value(r, k, ranking, mode) for r in groups[key]]) for k in range(5)]
        fig.add_trace(go.Scatter(x=list(range(5)), y=[m for m, _ in stats], name=group_label(key),
                                 mode="lines+markers", line={"color": COLORS.get(key, GRAY), "width": 2},
                                 error_y={"type": "data", "array": [s for _, s in stats], "visible": True}))
    fig.update_layout(title=title, height=height, margin={"t": 50},
                      xaxis={"title": "Experts removed per MoE layer (of 8)", "dtick": 1},
                      yaxis_title="Increase in val perplexity (%)" if show_pct else "Val perplexity",
                      hovermode="x unified", legend={"orientation": "h", "y": -0.2})
    return fig
