import numpy as np
import pytest

from weather_forecaster.regrid import (
    Points,
    Regridder,
    latitude_edges,
    latitude_weights,
    longitude_edges,
    longitude_weights,
)

# a fine grid with points on the poles, like the 0.25 degree one, and the model's coarse grid
FINE_LAT = np.linspace(-90, 90, 73)
FINE_LON = np.arange(0, 360, 2.5)
COARSE_LAT = np.arange(-87.1875, 90, 5.625)
COARSE_LON = np.arange(0, 360, 5.625)


def areas(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """(latitude, longitude) area of every cell on the unit sphere."""
    heights = np.diff(np.sin(np.deg2rad(latitude_edges(latitude))))
    west, east = longitude_edges(longitude)
    return heights[:, None] * np.deg2rad(east - west)[None, :]


def test_cells_cover_the_whole_sphere():
    assert areas(FINE_LAT, FINE_LON).sum() == pytest.approx(4 * np.pi)
    assert areas(COARSE_LAT, COARSE_LON).sum() == pytest.approx(4 * np.pi)


def test_every_target_cell_is_a_weighted_average():
    for weights in (
        latitude_weights(FINE_LAT, COARSE_LAT),
        longitude_weights(FINE_LON, COARSE_LON),
    ):
        assert (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(axis=1), 1)


def test_the_area_weighted_mean_is_conserved():
    field = np.random.default_rng(0).normal(size=(2, len(FINE_LAT), len(FINE_LON)))
    coarse = Regridder(FINE_LAT, FINE_LON, COARSE_LAT, COARSE_LON)(field)
    fine_area, coarse_area = areas(FINE_LAT, FINE_LON), areas(COARSE_LAT, COARSE_LON)
    np.testing.assert_allclose(
        (coarse * coarse_area).sum(axis=(-2, -1)), (field * fine_area).sum(axis=(-2, -1))
    )


def test_cells_that_nest_exactly_are_plain_area_averages():
    fine_lon = np.arange(0, 360, 45.0)
    coarse_lon = np.arange(22.5, 360, 90.0)  # each coarse cell is two whole fine cells
    weights = longitude_weights(fine_lon, coarse_lon)
    np.testing.assert_allclose(weights[0], [0.5, 0.5, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(weights[-1], [0, 0, 0, 0, 0, 0, 0.5, 0.5])


def test_a_cell_across_the_zero_meridian_takes_from_both_sides():
    coarse_lon = np.arange(0, 360, 90.0)  # the first cell runs from -45 to 45 degrees
    weights = longitude_weights(np.arange(0, 360, 45.0), coarse_lon)
    np.testing.assert_allclose(weights[0], [0.5, 0.25, 0, 0, 0, 0, 0, 0.25])


def test_grid_order_does_not_matter():
    field = np.random.default_rng(1).normal(size=(len(FINE_LAT), len(FINE_LON)))
    expected = Regridder(FINE_LAT, FINE_LON, COARSE_LAT, COARSE_LON)(field)
    # north to south, and longitudes from -180 as forecast centres often send them
    shift = len(FINE_LON) // 2
    flipped = np.roll(field[::-1], shift, axis=-1)
    longitude = np.roll(FINE_LON, shift)
    longitude = np.where(longitude >= 180, longitude - 360, longitude)
    regrid = Regridder(FINE_LAT[::-1], longitude, COARSE_LAT, COARSE_LON)
    np.testing.assert_allclose(regrid(flipped), expected)


def test_a_constant_field_stays_constant():
    coarse = Regridder(FINE_LAT, FINE_LON, COARSE_LAT, COARSE_LON)(np.full((73, 144), 5.0))
    np.testing.assert_allclose(coarse, 5.0)


def test_a_descending_target_grid_is_refused():
    with pytest.raises(ValueError, match="ascending"):
        Regridder(FINE_LAT, FINE_LON, COARSE_LAT[::-1], COARSE_LON)


def test_points_are_exact_on_a_field_that_changes_linearly():
    latitude, longitude = (
        np.array([-80.0, -12.3, 0.0, 41.7, 86.0]),
        np.array([3, 100, 181, 200, 350.0]),
    )
    field = 2 * COARSE_LAT[:, None] + 0.1 * COARSE_LON[None, :]
    inside = longitude <= COARSE_LON[-1]
    values = Points(COARSE_LAT, COARSE_LON, latitude, longitude)(field)
    np.testing.assert_allclose(values[inside], (2 * latitude + 0.1 * longitude)[inside])


def test_points_land_on_grid_points_exactly():
    field = np.random.default_rng(0).normal(size=(3, len(COARSE_LAT), len(COARSE_LON)))
    points = Points(COARSE_LAT, COARSE_LON, COARSE_LAT[[0, 7, 31]], COARSE_LON[[0, 20, 63]])
    np.testing.assert_allclose(points(field), field[:, [0, 7, 31], [0, 20, 63]])


def test_points_wrap_round_the_globe():
    # halfway between the last column and the first, one turn later
    field = np.zeros((len(COARSE_LAT), len(COARSE_LON)))
    field[:, -1], field[:, 0] = 10.0, 20.0
    halfway = (COARSE_LON[-1] + 360) / 2
    for longitude in (halfway, halfway - 360):
        assert Points(COARSE_LAT, COARSE_LON, [0.0], [longitude])(field) == pytest.approx([15.0])


def test_points_read_a_grid_listed_north_to_south_from_minus_180():
    rng = np.random.default_rng(1)
    field = rng.normal(size=(len(FINE_LAT), len(FINE_LON)))
    latitude, longitude = rng.uniform(-90, 90, 20), rng.uniform(0, 360, 20)
    expected = Points(FINE_LAT, FINE_LON, latitude, longitude)(field)
    flipped = np.roll(field[::-1], len(FINE_LON) // 2, axis=1)
    shifted = np.roll(FINE_LON, len(FINE_LON) // 2)
    shifted = np.where(shifted >= 180, shifted - 360, shifted)
    np.testing.assert_allclose(
        Points(FINE_LAT[::-1], shifted, latitude, longitude)(flipped), expected
    )


def test_points_beyond_the_outer_rows_take_the_outer_row():
    field = COARSE_LAT[:, None] * np.ones((1, len(COARSE_LON)))
    values = Points(COARSE_LAT, COARSE_LON, [89.9, -89.9], [10.0, 10.0])(field)
    np.testing.assert_allclose(values, [COARSE_LAT[-1], COARSE_LAT[0]])
