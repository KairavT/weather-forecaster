import numpy as np
import pytest

from weather_forecaster.plots import (
    Panel,
    atlantic_view,
    crossing,
    forecast_maps,
    lead_time_chart,
    live_maps,
    rollout_gain_chart,
    training_history_chart,
)


def test_crossing_is_read_off_the_line_between_two_scores():
    days = np.array([0.0, 1.0, 2.0, 3.0])
    assert crossing(days, np.array([0.0, 2.0, 4.0, 6.0]), 3.0) == 1.5


def test_crossing_is_none_when_the_threshold_is_never_reached():
    assert crossing(np.arange(3.0), np.array([0.0, 1.0, 2.0]), 5.0) is None


def test_lead_time_chart_draws_one_panel_per_field(tmp_path):
    panels = [
        Panel("A", [1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 5.0, 6.0], 3.5, {1: 3.0}),
        Panel("B", [0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], 0.9),
    ]
    figure = lead_time_chart([6, 12, 18, 24], panels)
    assert [axes.get_title(loc="left") for axes in figure.axes] == ["A", "B"]
    figure.savefig(tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 10_000


def test_atlantic_view_puts_greenwich_in_the_middle_and_closes_the_map():
    longitude = np.array([0.0, 90.0, 180.0, 270.0])
    east, centred = atlantic_view(longitude, np.array([[0.0, 1.0, 2.0, 3.0]]))
    assert east.tolist() == [-180.0, -90.0, 0.0, 90.0, 180.0]
    assert centred.tolist() == [[2.0, 3.0, 0.0, 1.0, 2.0]]


def test_forecast_maps_draw_truth_above_forecast_for_every_lead_time(tmp_path):
    longitude = np.linspace(0, 360, 16, endpoint=False)
    latitude = np.linspace(-78.75, 78.75, 8)
    waves = (
        np.sin(np.deg2rad(longitude))[None, None, :] * np.cos(np.deg2rad(latitude))[None, :, None]
    )
    truth = 1000 * waves * np.array([1.0, 2.0])[:, None, None]
    figure = forecast_maps(
        longitude,
        latitude,
        truth,
        0.8 * truth,
        (waves[0] > 0).astype(np.float32),
        headings=["After 1 day", "After 3 days"],
        notes=["error 1", "error 2"],
        band=300,
        title="A forecast",
        subtitle="Difference from usual",
        scale_label="units",
    )
    assert len(figure.axes) == 2 * 2 + 1  # two rows of maps and the colour scale
    figure.savefig(tmp_path / "maps.png")
    assert (tmp_path / "maps.png").stat().st_size > 10_000


def test_rollout_gain_chart_draws_one_line_per_field(tmp_path):
    gains = {"Z500": [5.0, 10.0, 20.0, 15.0], "T850": [2.0, -1.0, 4.0, 6.0]}
    figure = rollout_gain_chart([6, 12, 18, 24], gains)
    (axes,) = figure.axes
    assert [line.get_label() for line in axes.get_lines() if line.get_label() in gains] == [
        "Z500",
        "T850",
    ]
    assert axes.get_ylim()[0] < -1 and axes.get_ylim()[1] > 20
    figure.savefig(tmp_path / "gain.png")
    assert (tmp_path / "gain.png").stat().st_size > 10_000


def test_rollout_gain_chart_refuses_more_fields_than_colours():
    with pytest.raises(ValueError, match="at most"):
        rollout_gain_chart([6], {name: [1.0] for name in "ABCD"})


def test_training_history_chart_marks_each_phase_and_draws_each_run(tmp_path):
    histories = {"With": [5.0, 4.0, 3.0, 2.5, 2.0], "Without": [5.0, 4.2, 3.6, 3.3, 3.1]}
    figure = training_history_chart(histories, [(1, 2), (2, 2), (4, 1)], subtitle="error")
    (axes,) = figure.axes
    assert [line.get_label() for line in axes.get_lines() if line.get_label() in histories] == [
        "With",
        "Without",
    ]
    assert [text.get_text() for text in axes.texts][:3] == ["single steps", "2 steps", "4 steps"]
    # a line between phases, so two lines for three phases
    assert sum(line.get_xdata()[0] in (2.5, 4.5) for line in axes.get_lines()) == 2
    figure.savefig(tmp_path / "history.png")
    assert (tmp_path / "history.png").stat().st_size > 10_000


def test_training_history_chart_refuses_more_runs_than_colours():
    with pytest.raises(ValueError, match="at most"):
        training_history_chart({name: [1.0] for name in "ABCD"}, [(1, 1)], subtitle="")


def test_live_maps_draw_one_map_per_lead_time_on_one_scale(tmp_path):
    longitude = np.linspace(0, 360, 16, endpoint=False)
    latitude = np.linspace(-78.75, 78.75, 8)
    waves = np.sin(np.deg2rad(longitude))[None, :] * np.cos(np.deg2rad(latitude))[:, None]
    maps = np.stack([k * waves for k in range(1, 6)])
    figure = live_maps(
        longitude,
        latitude,
        maps,
        (waves > 0).astype(np.float32),
        headings=[f"Day {k}" for k in range(1, 6)],
        band=0.5,
        title="A forecast",
        subtitle="Difference from usual",
        scale_label="units",
    )
    titles = [axes.get_title(loc="left") for axes in figure.axes]
    assert titles == ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5", ""]  # and the colour scale
    figure.savefig(tmp_path / "live.png")
    assert (tmp_path / "live.png").stat().st_size > 10_000


def test_live_maps_need_a_heading_for_every_map():
    with pytest.raises(ValueError, match="heading"):
        live_maps(
            np.arange(4.0),
            np.arange(2.0),
            np.zeros((2, 2, 4)),
            np.zeros((2, 4)),
            headings=["one"],
            band=1,
            title="",
            subtitle="",
            scale_label="",
        )
