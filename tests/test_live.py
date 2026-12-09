import numpy as np
import pytest

from weather_forecaster import metrics
from weather_forecaster.live import (
    SCORED,
    LiveModel,
    check_state,
    daily,
    forecast,
    load_archive,
    load_live,
    merge_scores,
    prune,
    save_forecast,
    score_archive,
    summary,
    usual,
)
from weather_forecaster.stepper import Scales
from weather_forecaster.train_stepper import (
    StepperConfig,
    StepperResult,
    build_stepper,
    save_stepper,
)

LATITUDE = np.linspace(-78.75, 78.75, 8)
LONGITUDE = np.linspace(0, 360, 16, endpoint=False)
MEAN = np.array([54000.0, 275.0, 280.0], dtype=np.float32)
STD = np.array([3000.0, 15.0, 20.0], dtype=np.float32)
START = np.datetime64("2026-12-09T00", "h")


@pytest.fixture
def model():
    """An untrained stepper on the scored fields, which predicts no change at all."""
    config = StepperConfig(list(SCORED.values()), static=["land_sea_mask"], width=16, blocks=1)
    scales = Scales(MEAN, STD, STD / 10)
    land = (np.sin(np.deg2rad(LONGITUDE))[None, :] * np.ones((8, 1)) > 0).astype(np.float32)
    usual_weather = np.arange(54, dtype=np.float32)[:, None, None, None] * np.ones((1, 3, 8, 16))
    return LiveModel(
        StepperResult(build_stepper(config, scales), scales),
        config,
        LATITUDE,
        LONGITUDE,
        {"land_sea_mask": land},
        usual_weather.astype(np.float32),
    )


def state(seed=0):
    noise = np.random.default_rng(seed).normal(size=(3, 8, 16))
    return (MEAN[:, None, None] + STD[:, None, None] * noise).astype(np.float32)


def test_a_forecast_comes_back_in_real_units(model):
    steps = forecast(model, state(), START, 8)
    assert steps.shape == (8, 3, 8, 16)
    np.testing.assert_allclose(steps, np.broadcast_to(state(), steps.shape), rtol=1e-5)


def test_daily_keeps_one_step_a_day_of_the_scored_fields(model):
    steps = np.arange(40, dtype=np.float32)[:, None, None, None] * np.ones((1, 3, 8, 16))
    kept = daily(model, steps)
    assert kept.shape == (10, 3, 8, 16)
    assert kept[:, 0, 0, 0].tolist() == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def test_a_plausible_state_is_accepted(model):
    check_state(model, state())


def test_a_state_in_the_wrong_units_is_refused(model):
    wrong = state()
    wrong[0] /= 9.80665  # geopotential height in metres instead of geopotential
    with pytest.raises(ValueError, match="geopotential_500 looks wrong"):
        check_state(model, wrong)


def test_a_state_with_missing_values_is_refused(model):
    missing = state()
    missing[1, 2, 3] = np.nan
    with pytest.raises(ValueError, match="missing"):
        check_state(model, missing)


def test_the_usual_weather_is_looked_up_by_week_of_the_year(model):
    times = np.array(["2026-01-05T00", "2026-12-09T00"], dtype="datetime64[h]")
    assert usual(model, times)[:, 0, 0, 0].tolist() == [2, 50]


def test_kept_forecasts_are_scored_once_they_reach_the_analysis(tmp_path):
    analysis = state(1)
    day = np.timedelta64(24, "h")
    for days_before, seed in ((1, 2), (3, 3), (11, 4)):
        save_forecast(tmp_path, START - days_before * day, np.stack([state(seed)] * 10))
    save_forecast(tmp_path, START - np.timedelta64(12, "h"), np.stack([state(5)] * 10))
    records = score_archive(load_archive(tmp_path), START, analysis, LATITUDE)
    assert [(record["start"], record["lead_days"]) for record in records] == [
        ("2026-12-06T00", 3),
        ("2026-12-08T00", 1),
    ]
    expected = metrics.rmse(state(3)[2], analysis[2], LATITUDE)
    assert records[0]["T2M"] == pytest.approx(expected)


def test_scores_for_the_same_forecast_and_lead_time_are_replaced():
    old = [{"start": "a", "lead_days": 1, "Z500": 5.0}, {"start": "a", "lead_days": 2, "Z500": 6.0}]
    merged = merge_scores(old, [{"start": "a", "lead_days": 1, "Z500": 7.0}])
    assert [record["Z500"] for record in merged] == [7.0, 6.0]


def test_forecasts_too_old_to_score_are_deleted(tmp_path):
    day = np.timedelta64(24, "h")
    for days_before in (9, 10, 12):
        save_forecast(tmp_path, START - days_before * day, np.zeros((10, 3, 8, 16)))
    prune(tmp_path, START)
    assert list(load_archive(tmp_path)) == [START - 9 * day]


def test_the_summary_averages_squared_errors_before_the_root():
    scores = [
        {"start": s, "lead_days": 1, "Z500": z, "T850": 1.0, "T2M": 1.0}
        for s, z in (("a", 3.0), ("b", 4.0))
    ]
    table = summary(scores)
    assert list(table) == [1] and table[1]["forecasts"] == 2
    assert table[1]["Z500"] == pytest.approx(np.sqrt(12.5))


def test_the_packed_model_loads(tmp_path, model):
    save_stepper(model.result, model.config, tmp_path / "stepper.pt")
    np.savez(
        tmp_path / "maps.npz",
        latitude=LATITUDE,
        longitude=LONGITUDE,
        usual=model.usual,
        usual_fields=np.array(list(SCORED)),
        land_sea_mask=model.maps["land_sea_mask"],
    )
    loaded = load_live(tmp_path)
    np.testing.assert_array_equal(loaded.static("land_sea_mask"), model.maps["land_sea_mask"])
    np.testing.assert_allclose(forecast(loaded, state(), START, 2)[-1], state(), rtol=1e-5)
