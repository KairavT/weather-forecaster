"""Charts of the results.

Colours, line widths and fonts are fixed here so that every figure in the repo matches. The
figures are built on matplotlib's Figure directly, without pyplot, so they need no display.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"  # the model the chart is about
ORANGE = "#eb6834"  # the model it is compared with
# one colour per field, in this order, when several fields share a chart
FIELD_COLOURS = [BLUE, ORANGE, "#1baf7a"]
FONTS = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
# for maps of a difference: blue below zero, red above, light grey where there is none
BELOW = ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"]
NEUTRAL = "#f0efec"
ABOVE = ["#f8d0cc", "#f09a94", "#e34948", "#b52a2c", "#7a1518"]
COAST = "#3a3a38"


@dataclass(frozen=True)
class Panel:
    """One field's scores: the stepper and persistence at every lead time, and the rest."""

    title: str
    stepper: list[float]
    persistence: list[float]
    weekly_climatology: float
    cnn: dict[int, float] = field(default_factory=dict)  # lead time in days -> RMSE


def crossing(lead_days: np.ndarray, values: np.ndarray, threshold: float) -> float | None:
    """Lead time at which values first rise above threshold, or None if they never do.

    Scores are only known every 6 hours, so the crossing is read off the straight line
    between the last score below the threshold and the first one above it.
    """
    above = np.flatnonzero(np.asarray(values) > threshold)
    if len(above) == 0:
        return None
    k = int(above[0])
    if k == 0:
        return float(lead_days[0])
    fraction = (threshold - values[k - 1]) / (values[k] - values[k - 1])
    return float(lead_days[k - 1] + fraction * (lead_days[k] - lead_days[k - 1]))


def _text(target, x, y, text, **style):
    style = {"fontsize": 10, "color": SECONDARY_INK, "family": FONTS} | style
    return target.text(x, y, text, **style)


def _dot(axes, x, y, color, size=7):
    """A marker with a ring in the background colour, so it stays readable on top of a line."""
    axes.plot(
        [x],
        [y],
        marker="o",
        markersize=size,
        color=color,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        linestyle="none",
        zorder=5,
        clip_on=False,
    )


def _style_axes(axes) -> None:
    axes.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, labelsize=9.5, length=0, pad=5)
    for label in (*axes.get_xticklabels(), *axes.get_yticklabels()):
        label.set_family(FONTS)


def lead_time_chart(lead_hours: list[int], panels: list[Panel]) -> Figure:
    """Error against lead time, one panel per field.

    Every forecast starts from the true state, so each curve starts at zero error. A dot marks
    where the stepper stops beating weekly climatology, the strongest no-model baseline.
    """
    days = np.concatenate([[0.0], np.asarray(lead_hours) / 24])
    figure = Figure(figsize=(10.8, 4.5), dpi=200, facecolor=SURFACE)
    grid = figure.add_gridspec(
        1, len(panels), left=0.045, right=0.915, top=0.70, bottom=0.13, wspace=0.55
    )

    for column, panel in enumerate(panels):
        axes = figure.add_subplot(grid[0, column])
        _style_axes(axes)
        stepper = np.concatenate([[0.0], panel.stepper])
        persistence = np.concatenate([[0.0], panel.persistence])

        axes.axhline(
            panel.weekly_climatology, color=SECONDARY_INK, linewidth=1.1, linestyle=(0, (4, 3))
        )
        axes.plot(days, persistence, color=MUTED, linewidth=1.6, solid_capstyle="round")
        axes.plot(days, stepper, color=BLUE, linewidth=2.2, solid_capstyle="round", zorder=4)
        for lead, value in panel.cnn.items():
            _dot(axes, lead, value, ORANGE, size=8)

        top = 1.08 * max(persistence.max(), stepper.max(), panel.weekly_climatology)
        axes.set_xlim(0, days[-1])
        axes.set_ylim(0, top)
        axes.set_xticks(np.arange(0, days[-1] + 1, 2))
        axes.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.10g}"))
        axes.set_xlabel("Lead time (days)", color=MUTED, fontsize=9.5, family=FONTS, labelpad=6)
        axes.set_title(panel.title, loc="left", color=INK, fontsize=11, family=FONTS, pad=10)

        # the two curves are named where they end. The dashed baseline is named in the legend
        # only, because persistence crosses it too often to leave room for a label.
        end = days[-1] + 0.25
        _text(axes, end, stepper[-1], "Stepper", va="center", clip_on=False)
        _text(axes, end, persistence[-1], "Persistence", va="center", clip_on=False)
        if panel.cnn:
            lead, value = max(panel.cnn.items())
            _text(axes, lead + 0.3, value - 0.012 * top, "CNN", va="top")

        level = crossing(days, stepper, panel.weekly_climatology)
        if level is not None:
            _dot(axes, level, panel.weekly_climatology, BLUE)
            _text(
                axes,
                level - 0.2,
                panel.weekly_climatology + 0.02 * top,
                f"level at {level:.1f} days",
                ha="right",
                va="bottom",
                fontsize=9.5,
            )

    _text(figure, 0.045, 0.93, "Forecast error by lead time", fontsize=14, color=INK, weight="bold")
    _text(
        figure,
        0.045,
        0.875,
        "Root mean squared error on the 2017 to 2018 test years. Lower is better.",
        fontsize=10.5,
    )
    handles = [
        Line2D([], [], color=BLUE, linewidth=2.2, label="Stepper"),
        Line2D([], [], color=MUTED, linewidth=1.6, label="Persistence"),
        Line2D(
            [],
            [],
            color=SECONDARY_INK,
            linewidth=1.1,
            linestyle=(0, (4, 3)),
            label="Weekly climatology",
        ),
    ]
    if any(panel.cnn for panel in panels):
        handles.append(
            Line2D(
                [],
                [],
                color=ORANGE,
                marker="o",
                markersize=8,
                markeredgecolor=SURFACE,
                linestyle="none",
                label="CNN, one network per lead time",
            )
        )
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.038, 0.855),
        ncols=len(handles),
        frameon=False,
        handlelength=1.8,
        columnspacing=1.8,
        prop={"family": FONTS, "size": 10},
        labelcolor=SECONDARY_INK,
    )
    return figure


def atlantic_view(longitude: np.ndarray, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder the columns to run from 180 W to 180 E, the way most world maps are drawn.

    The data runs east from Greenwich, which would cut Europe and Africa in half. The first
    column is repeated at the end so the map closes at the date line.
    """
    shift = int(np.searchsorted(longitude, 180))
    east, west = field[..., :shift], field[..., shift:]
    centred = np.concatenate([west, east, west[..., :1]], axis=-1)
    return np.concatenate([longitude[shift:] - 360, longitude[:shift], [longitude[shift]]]), centred


def forecast_maps(
    longitude: np.ndarray,
    latitude: np.ndarray,
    truth: np.ndarray,
    forecast: np.ndarray,
    land: np.ndarray,
    *,
    headings: list[str],
    notes: list[str],
    band: float,
    title: str,
    subtitle: str,
    scale_label: str,
) -> Figure:
    """What happened on top, what was forecast below, one column per lead time.

    truth and forecast hold one (latitude, longitude) map per column, as differences from the
    usual pattern, so highs and lows stand out. band is the width of one colour step. land is
    the land-sea mask, which draws the coastlines.
    """
    columns = len(headings)
    levels, colours, norm = _difference_scale(band)
    east, coast = atlantic_view(longitude, land)

    figure = Figure(figsize=(10.8, 5.5), dpi=200, facecolor=SURFACE)
    grid = figure.add_gridspec(
        2, columns, left=0.045, right=0.985, top=0.81, bottom=0.215, wspace=0.04, hspace=0.07
    )
    for row, (maps, name) in enumerate(((truth, "What happened"), (forecast, "Forecast"))):
        for column in range(columns):
            axes = figure.add_subplot(grid[row, column])
            filled = _draw_map(
                axes, longitude, latitude, maps[column], east, coast, levels, colours, norm
            )
            if row == 0:
                axes.set_title(
                    headings[column], loc="left", color=INK, fontsize=11, family=FONTS, pad=7
                )
            else:
                _text(axes, 0, -0.035, notes[column], transform=axes.transAxes, va="top")
            if column == 0:
                _text(
                    axes,
                    -0.035,
                    0.5,
                    name,
                    transform=axes.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=10.5,
                )

    _text(figure, 0.045, 0.94, title, fontsize=14, color=INK, weight="bold")
    _text(figure, 0.045, 0.885, subtitle, fontsize=10.5)
    _colour_bar(figure, filled, levels, 0.105, scale_label)
    return figure


def _difference_scale(band: float) -> tuple[np.ndarray, ListedColormap, BoundaryNorm]:
    """Colour levels for maps of a difference: ten steps of width band, centred on zero."""
    levels = band * (np.arange(-5, 5) + 0.5)
    colours = ListedColormap([*BELOW[1:], NEUTRAL, *ABOVE[:-1]]).with_extremes(
        under=BELOW[0], over=ABOVE[-1]
    )
    return levels, colours, BoundaryNorm(levels, colours.N)


def _draw_map(axes, longitude, latitude, field, east, coast, levels, colours, norm):
    """One world map of a field with the coastlines on top, centred on Greenwich."""
    _, field = atlantic_view(longitude, field)
    filled = axes.contourf(
        east, latitude, field, levels=levels, cmap=colours, norm=norm, extend="both"
    )
    axes.contour(east, latitude, coast, levels=[0.5], colors=COAST, linewidths=0.55)
    axes.set_aspect("equal")
    axes.set_xlim(east[0], east[-1])
    axes.set_ylim(latitude[0], latitude[-1])
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_color(AXIS)
        spine.set_linewidth(0.6)
    return filled


def _colour_bar(figure, filled, levels, bottom: float, label: str) -> None:
    """A horizontal colour scale under the maps, labelled below."""
    scale = figure.add_axes([0.25, bottom, 0.53, 0.024])
    bar = figure.colorbar(filled, cax=scale, orientation="horizontal", ticks=levels)
    bar.outline.set_visible(False)
    scale.tick_params(colors=MUTED, labelsize=9, length=0, pad=4)
    scale.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+,.10g}"))
    for label_text in scale.get_xticklabels():
        label_text.set_family(FONTS)
    _text(figure, 0.515, 0.02, label, ha="center", va="bottom", fontsize=9.5)


def live_maps(
    longitude: np.ndarray,
    latitude: np.ndarray,
    maps: np.ndarray,
    land: np.ndarray,
    *,
    headings: list[str],
    band: float,
    title: str,
    subtitle: str,
    scale_label: str,
    columns: int = 3,
) -> Figure:
    """A grid of maps of one field, one per lead time, all on the same colour scale.

    maps holds one (latitude, longitude) map per heading, as differences from the usual
    weather, so what is unusual stands out. band is the width of one colour step.
    """
    if len(maps) != len(headings):
        raise ValueError("every map needs a heading")
    rows = -(-len(maps) // columns)
    levels, colours, norm = _difference_scale(band)
    east, coast = atlantic_view(longitude, land)

    figure = Figure(figsize=(10.8, 2.15 + 2.05 * rows), dpi=200, facecolor=SURFACE)
    height = figure.get_figheight()
    grid = figure.add_gridspec(
        rows,
        columns,
        left=0.045,
        right=0.985,
        top=1 - 1.15 / height,
        bottom=1.0 / height,
        wspace=0.04,
        hspace=0.22,
    )
    for k, (one_map, heading) in enumerate(zip(maps, headings)):
        axes = figure.add_subplot(grid[k // columns, k % columns])
        filled = _draw_map(axes, longitude, latitude, one_map, east, coast, levels, colours, norm)
        axes.set_title(heading, loc="left", color=INK, fontsize=11, family=FONTS, pad=7)

    _text(figure, 0.045, 1 - 0.36 / height, title, fontsize=14, color=INK, weight="bold")
    _text(figure, 0.045, 1 - 0.66 / height, subtitle, fontsize=10.5)
    _colour_bar(figure, filled, levels, 0.5 / height, scale_label)
    return figure


def rollout_gain_chart(lead_hours: list[int], gains: dict[str, list[float]]) -> Figure:
    """How much lower the error is with rollout training, in percent, by lead time.

    gains maps a field's name to 100 * (1 - error with rollouts / error without) at every
    lead time, so a line above zero means rollouts helped at that lead time.
    """
    if len(gains) > len(FIELD_COLOURS):
        raise ValueError(f"at most {len(FIELD_COLOURS)} fields fit on one chart")
    days = np.asarray(lead_hours) / 24
    figure = Figure(figsize=(7.6, 4.6), dpi=200, facecolor=SURFACE)
    axes = figure.add_axes([0.085, 0.13, 0.76, 0.57])
    _style_axes(axes)
    axes.spines["bottom"].set_visible(False)  # the zero line is the baseline

    values = np.array(list(gains.values()))
    low, high = min(0.0, values.min()), max(0.0, values.max())
    pad = 0.08 * (high - low or 1.0)
    axes.set_ylim(low - pad if low < 0 else 0, high + pad)
    axes.set_xlim(0, days[-1])
    axes.set_xticks(np.arange(0, days[-1] + 1, 2))
    axes.axhline(0, color=AXIS, linewidth=1)
    axes.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    axes.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:+.10g}%" if round(value, 6) else "0%")
    )
    axes.set_xlabel("Lead time (days)", color=MUTED, fontsize=9.5, family=FONTS, labelpad=6)
    for label in (*axes.get_xticklabels(), *axes.get_yticklabels()):
        label.set_family(FONTS)

    for (name, gain), colour in zip(gains.items(), FIELD_COLOURS):
        axes.plot(days, gain, color=colour, linewidth=2, solid_capstyle="round", label=name)
    # names go at the line ends only where they cannot be confused; the legend always has them
    ends = values[:, -1]
    if len(ends) == 1 or np.diff(np.sort(ends)).min() > 0.06 * (high - low + 2 * pad):
        for name, end in zip(gains, ends):
            _text(axes, days[-1] + 0.2, end, name, va="center", clip_on=False)

    _text(figure, 0.085, 0.925, "What rollout training adds", fontsize=14, color=INK, weight="bold")
    _text(
        figure,
        0.085,
        0.885,
        "How much lower the test error is when the stepper trains on rollouts than when\n"
        "the same network trains on single steps only. Above zero, rollouts help.",
        fontsize=10.5,
        va="top",
    )
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(-0.012, 1.04),
        ncols=len(gains),
        frameon=False,
        handlelength=1.8,
        columnspacing=1.8,
        prop={"family": FONTS, "size": 10},
        labelcolor=SECONDARY_INK,
    )
    return figure


def training_history_chart(
    histories: dict[str, list[float]], phases: list[tuple[int, int]], *, subtitle: str
) -> Figure:
    """Validation error after every epoch, one line per training run.

    histories maps a run's name to its error after each epoch, the run the chart is about
    first. phases are that run's (rollout length, epochs) in training order. They are marked
    along the top, so a drop in the error can be lined up with a change in the training.
    """
    if len(histories) > len(FIELD_COLOURS):
        raise ValueError(f"at most {len(FIELD_COLOURS)} runs fit on one chart")
    figure = Figure(figsize=(7.6, 4.6), dpi=200, facecolor=SURFACE)
    axes = figure.add_axes([0.085, 0.13, 0.715, 0.53])
    _style_axes(axes)

    values = np.array([v for history in histories.values() for v in history])
    low, high = values.min(), values.max()
    pad = 0.06 * (high - low or 1.0)
    longest = max(len(history) for history in histories.values())
    axes.set_xlim(0.5, longest + 0.5)
    axes.set_ylim(low - pad, high + pad)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    axes.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.10g}"))
    axes.set_xlabel("Epoch", color=MUTED, fontsize=9.5, family=FONTS, labelpad=6)
    for label in (*axes.get_xticklabels(), *axes.get_yticklabels()):
        label.set_family(FONTS)

    # a hairline where the rollout length changes, and the length above each phase
    first = 1
    for horizon, epochs in phases:
        last = first + epochs - 1
        if first > 1:
            axes.axvline(first - 0.5, color=AXIS, linewidth=1, zorder=1)
        name = "single steps" if horizon == 1 else f"{horizon} steps"
        _text(
            axes,
            (first + last) / 2,
            1.03,
            name,
            transform=axes.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
        first = last + 1

    for (name, history), colour in zip(histories.items(), FIELD_COLOURS):
        epochs = np.arange(1, len(history) + 1)
        axes.plot(epochs, history, color=colour, linewidth=2, solid_capstyle="round", label=name)
        _dot(axes, epochs[-1], history[-1], colour, size=8)
    # names go at the line ends only where they cannot be confused; the legend always has them
    ends = np.array([history[-1] for history in histories.values()])
    if len(ends) == 1 or np.diff(np.sort(ends)).min() > 0.06 * (high - low + 2 * pad):
        for (name, history), end in zip(histories.items(), ends):
            label = f"{name}, {end:,.0f}"
            _text(axes, len(history) + 0.9, end, label, va="center", clip_on=False)

    _text(
        figure,
        0.085,
        0.925,
        "Validation error during training",
        fontsize=14,
        color=INK,
        weight="bold",
    )
    _text(figure, 0.085, 0.885, subtitle, fontsize=10.5, va="top")
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(-0.012, 1.1),
        ncols=len(histories),
        frameon=False,
        handlelength=1.8,
        columnspacing=1.8,
        prop={"family": FONTS, "size": 10},
        labelcolor=SECONDARY_INK,
    )
    return figure
