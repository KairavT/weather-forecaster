import json
import zipfile

import h5py
import numpy as np
import pytest

from weather_forecaster.era5 import LocalERA5
from weather_forecaster.weatherbench1 import convert, read_year

LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625


def yearly_file(path, year, variable="z", hours=None, latitude=LATITUDE):
    """A file shaped like the original WeatherBench ones: hourly, one year, one field."""
    if hours is None:
        hours = (
            np.datetime64(f"{year + 1}-01-01") - np.datetime64(f"{year}-01-01")
        ).item().days * 24
    # every value is the hour of the year plus the year, so any time step can be checked
    field = (
        np.arange(hours, dtype=np.float32)[:, None, None] + year + np.zeros((32, 64), np.float32)
    )
    with h5py.File(path, "w") as file:
        file["lat"], file["lon"] = latitude, LONGITUDE
        file["time"] = np.arange(hours, dtype=np.int64)
        file["time"].attrs["units"] = f"hours since {year}-01-01"
        file["level"] = np.int32(500)
        file[variable] = field
    return field


def zipped(tmp_path, name, years, changes=None):
    """A zip of yearly files, where changes maps a year to what is different about its file."""
    archive = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for year in years:
            nc = tmp_path / f"{name}_{year}_5.625deg.nc"
            yearly_file(nc, year, **(changes or {}).get(year, {}))
            out.write(nc, nc.name)
    return archive


def test_a_yearly_file_is_read_with_its_times_and_grid(tmp_path):
    field = yearly_file(tmp_path / "z.nc", 2017, hours=30)
    times, read, latitude, longitude = read_year((tmp_path / "z.nc").read_bytes())
    assert times[0] == np.datetime64("2017-01-01T00", "h") and times[-1] == np.datetime64(
        "2017-01-02T05", "h"
    )
    np.testing.assert_array_equal(read, field)
    np.testing.assert_array_equal(latitude, LATITUDE)
    np.testing.assert_array_equal(longitude, LONGITUDE)


def test_every_6th_hour_is_kept_across_years_and_reads_like_era5(tmp_path):
    archive = zipped(tmp_path, "geopotential_500", [2016, 2017])
    convert({"geopotential_500": archive}, tmp_path / "out", years=(2016, 2017), log=lambda _: None)

    data = LocalERA5(tmp_path / "out")
    assert data.channels == ["geopotential_500"]
    assert data.times[0] == np.datetime64("2016-01-01T00", "h")
    assert data.times[-1] == np.datetime64("2017-12-31T18", "h")
    field = data.channel("geopotential_500")
    assert field.shape == (4 * (366 + 365), 32, 64)
    # 2016 is a leap year, so 2017 starts 366 days in; every value is hour of the year + year
    assert field[1, 0, 0] == 6 + 2016 and field[4 * 366, 0, 0] == 0 + 2017
    assert field[-1, 0, 0] == 8754 + 2017
    np.testing.assert_array_equal(data.latitude, LATITUDE)


def test_a_second_field_is_added_without_losing_the_first(tmp_path):
    out = tmp_path / "out"
    convert({"z": zipped(tmp_path, "z", [2017])}, out, years=(2017, 2017), log=lambda _: None)
    convert({"t": zipped(tmp_path, "t", [2017])}, out, years=(2017, 2017), log=lambda _: None)
    assert json.loads((out / "meta.json").read_text())["channels"] == ["z", "t"]


def test_files_that_do_not_fit_together_are_refused(tmp_path):
    def quiet(_):
        pass

    with pytest.raises(ValueError, match="no file for 2018"):
        convert({"z": zipped(tmp_path, "z", [2017])}, tmp_path / "a", years=(2017, 2018), log=quiet)
    short = zipped(tmp_path, "short", [2017], {2017: {"hours": 100}})
    with pytest.raises(ValueError, match="every hour"):
        convert({"z": short}, tmp_path / "b", years=(2017, 2017), log=quiet)
    shifted = zipped(tmp_path, "grid", [2016, 2017], {2017: {"latitude": LATITUDE + 1}})
    with pytest.raises(ValueError, match="different grid"):
        convert({"z": shifted}, tmp_path / "c", years=(2016, 2017), log=quiet)
