"""Render compact, self-contained report figures using a headless canvas."""

import base64
import io
import math
from collections import defaultdict
from dataclasses import dataclass

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from volatility_forecasting.evaluation.analysis import Analysis, RollingLoss
from volatility_forecasting.evaluation.inputs import MODELS
from volatility_forecasting.evaluation.metrics import CalibrationBin

COLORS = ("#3c506f", "#b45020", "#007d72")


@dataclass(frozen=True, slots=True)
class Chart:
    symbol: str
    rolling: str | None
    calibration: str | None


def render_charts(analysis: Analysis) -> list[Chart]:
    rolling: dict[str, dict[int, dict[str, list[RollingLoss]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    bins: dict[str, dict[int, dict[str, list[CalibrationBin]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in analysis.rolling:
        if row.group.period == "holdout":
            rolling[row.group.symbol][row.group.horizon][row.model].append(row)
    for group, model, entry in analysis.bins:
        if group.period == "holdout":
            bins[group.symbol][group.horizon][model].append(entry)
    return [
        Chart(symbol, rolling_chart(rolling[symbol]), calibration_chart(bins[symbol]))
        for symbol in sorted(set(rolling) | set(bins))
    ]


def rolling_chart(by_horizon: dict[int, dict[str, list[RollingLoss]]]) -> str | None:
    if not any(
        row.qlike is not None
        for models in by_horizon.values()
        for rows in models.values()
        for row in rows
    ):
        return None
    fig = Figure(figsize=(9, 2.2 * len(by_horizon)), layout="constrained")
    axes = fig.subplots(len(by_horizon), 1, squeeze=False, sharex=True)
    for index, (horizon, models) in enumerate(sorted(by_horizon.items())):
        ax = axes[index, 0]
        for model, color in zip(MODELS, COLORS, strict=True):
            rows = models.get(model, [])
            ax.plot(
                [row.origin for row in rows],
                [row.qlike if row.qlike is not None else math.nan for row in rows],
                label=model,
                color=color,
                linewidth=1.4,
            )
        ax.set_title(f"{horizon} sessions", loc="left", fontsize=10)
        ax.set_ylabel("QLIKE")
        ax.grid(axis="y", alpha=0.2)
        if index == 0:
            ax.legend(loc="best", fontsize=8, ncols=len(MODELS), frameon=False)
    return embed_png(fig)


def calibration_chart(
    by_horizon: dict[int, dict[str, list[CalibrationBin]]],
) -> str | None:
    if not by_horizon:
        return None
    columns = min(3, len(by_horizon))
    rows = math.ceil(len(by_horizon) / columns)
    fig = Figure(figsize=(3 * columns, 2.85 * rows), layout="constrained")
    axes = fig.subplots(rows, columns, squeeze=False)
    for index, (horizon, models) in enumerate(sorted(by_horizon.items())):
        ax = axes.flat[index]
        extent = 100 * max(
            max(entry.mean_forecast_variance, entry.mean_realized_variance)
            for entries in models.values()
            for entry in entries
        )
        ax.plot([0, extent], [0, extent], linestyle="--", linewidth=1, color="#8893a2")
        for model, color in zip(MODELS, COLORS, strict=True):
            entries = models.get(model, [])
            ax.scatter(
                [100 * bin_.mean_forecast_variance for bin_ in entries],
                [100 * bin_.mean_realized_variance for bin_ in entries],
                label=model,
                color=color,
                s=23,
            )
        ax.set(xlabel="Forecast variance × 100", ylabel="Realized variance × 100")
        ax.set_title(f"{horizon} sessions", loc="left", fontsize=10)
        ax.grid(alpha=0.2)
        if index == 0:
            ax.legend(loc="best", fontsize=7, frameon=False)
    for index in range(len(by_horizon), rows * columns):
        axes.flat[index].set_visible(False)
    return embed_png(fig)


def embed_png(fig: Figure) -> str:
    buffer = io.BytesIO()
    canvas = FigureCanvasAgg(fig)
    canvas.print_png(buffer)  # type: ignore[no-untyped-call]
    return base64.b64encode(buffer.getvalue()).decode("ascii")
