"""Multi-objective desirability cards.

The radar plots the five desirability axes the B4 reward is built from. Two
choices here are deliberate and worth stating, because a radar chart can
easily imply things the numbers do not support:

1. **The axes are not equally important.** The reward weights them 0.30 /
   0.30 / 0.15 / 0.15 / 0.10, so the axis labels carry their weight. A reader
   who sees a large polygon should be able to tell whether it is large in the
   directions that counted.
2. **Surrogate and reality are plotted separately.** `d_docking` is what the
   docking surrogate promised; `d_real_docking` is what GNINA actually
   returned for the same molecule. Step 10 showed the gap between those two
   is where reward hacking lives, so the card draws both rather than quietly
   choosing one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.utils.config import load_config

LEAD_COLOR = "#22d3ee"
REFERENCE_COLOR = "#fbbf24"
REAL_COLOR = "#f472b6"

#: (csv column, display label, config weight key)
AXES: tuple[tuple[str, str, str], ...] = (
    ("d_potency", "Potency (LCB)", "potency_lcb"),
    ("d_docking", "Docking", "docking_surrogate"),
    ("d_qed", "Drug-likeness", "qed"),
    ("d_sa_score", "Synthesisability", "sa_score"),
    ("d_admet", "Safety (hERG/DILI)", "admet_safety"),
)


@dataclass(frozen=True)
class RadarSeries:
    """One closed polygon: labels, values, and what it represents."""

    name: str
    labels: tuple[str, ...]
    values: tuple[float, ...]
    color: str

    def closed(self) -> tuple[tuple[str, ...], tuple[float, ...]]:
        """Repeat the first point so the polygon closes."""
        if not self.labels:
            return (), ()
        return self.labels + (self.labels[0],), self.values + (self.values[0],)


def axis_weights(config: dict[str, Any] | None = None) -> dict[str, float]:
    cfg = config if config is not None else load_config()
    return dict(cfg["multi_objective_scoring"]["weights"])


def axis_labels(config: dict[str, Any] | None = None, *, with_weights: bool = True) -> tuple[str, ...]:
    """Axis names, annotated with the weight each carries in the reward."""
    if not with_weights:
        return tuple(label for _, label, _ in AXES)
    weights = axis_weights(config)
    return tuple(
        f"{label}<br><span style='font-size:9px'>w={weights.get(key, float('nan')):.2f}</span>"
        for _, label, key in AXES
    )


def series_from_row(
    row: pd.Series,
    name: str,
    color: str,
    *,
    config: dict[str, Any] | None = None,
    use_real_docking: bool = False,
) -> RadarSeries:
    """Build one polygon from a validated-lead row.

    With `use_real_docking`, the docking axis is replaced by the desirability
    of the affinity GNINA actually returned, so the series answers "what did
    we get" rather than "what did the model expect".
    """
    values: list[float] = []
    for column, _, _ in AXES:
        source = column
        if use_real_docking and column == "d_docking":
            source = "d_real_docking"
        raw = row.get(source, np.nan)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        values.append(0.0 if not np.isfinite(value) else float(np.clip(value, 0.0, 1.0)))
    return RadarSeries(
        name=name,
        labels=axis_labels(config),
        values=tuple(values),
        color=color,
    )


def weighted_geometric_score(
    row: pd.Series,
    *,
    config: dict[str, Any] | None = None,
    use_real_docking: bool = False,
) -> float:
    """Recompute the aggregate from the axes on screen.

    The CSV already carries `b4_surrogate_score` and `b4_real_docking_score`;
    this exists so the number under the card is demonstrably the aggregate of
    the five axes drawn above it, rather than a value the reader has to take
    on faith. It uses the same weighted-geometric mean the scorer uses.
    """
    weights = axis_weights(config)
    total_w = 0.0
    log_total = 0.0
    for column, _, key in AXES:
        source = "d_real_docking" if (use_real_docking and column == "d_docking") else column
        try:
            value = float(row.get(source, np.nan))
        except (TypeError, ValueError):
            value = float("nan")
        if not np.isfinite(value):
            continue
        w = float(weights.get(key, 0.0))
        if w <= 0.0:
            continue
        total_w += w
        log_total += w * float(np.log(np.clip(value, 1e-9, 1.0)))
    if total_w <= 0.0:
        return float("nan")
    return float(np.exp(log_total / total_w))


def build_radar(
    series: Sequence[RadarSeries],
    *,
    title: str = "",
    height: int = 420,
) -> Any:
    """Assemble the plotly radar. Imported lazily so tests stay dependency-free."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for item in series:
        labels, values = item.closed()
        fig.add_trace(
            go.Scatterpolar(
                r=list(values),
                theta=list(labels),
                name=item.name,
                mode="lines+markers",
                line={"color": item.color, "width": 2},
                marker={"size": 6, "color": item.color},
                fill="toself",
                fillcolor=_fill(item.color),
                hovertemplate="%{theta}<br>desirability %{r:.3f}<extra>" + item.name + "</extra>",
            )
        )
    fig.update_layout(
        polar={
            "bgcolor": "rgba(15,23,42,0.35)",
            "radialaxis": {
                "visible": True,
                "range": [0, 1],
                "tickvals": [0.0, 0.25, 0.5, 0.75, 1.0],
                "tickfont": {"size": 9},
                "gridcolor": "rgba(148,163,184,0.35)",
            },
            "angularaxis": {
                "tickfont": {"size": 10},
                "gridcolor": "rgba(148,163,184,0.25)",
            },
        },
        showlegend=True,
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.18, "x": 0.0},
        margin={"l": 60, "r": 60, "t": 46 if title else 18, "b": 60},
        height=height,
        title=title or None,
    )
    return fig


def _fill(hex_color: str, alpha: float = 0.18) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def surrogate_gap(row: pd.Series) -> float:
    """How far the docking surrogate overshot reality, in desirability units.

    Positive means the surrogate promised more than GNINA delivered. This is
    the per-molecule version of the Step 10 finding that B4's selection model
    carries no uncertainty penalty.
    """
    try:
        promised = float(row.get("d_docking", np.nan))
        delivered = float(row.get("d_real_docking", np.nan))
    except (TypeError, ValueError):
        return float("nan")
    if not (np.isfinite(promised) and np.isfinite(delivered)):
        return float("nan")
    return promised - delivered
