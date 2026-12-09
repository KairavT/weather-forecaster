import io
import json
import urllib.error

import eccodes
import numpy as np
import pytest

from weather_forecaster.era5 import Channel
from weather_forecaster.opendata import (
    analysis,
    decode,
    file_url,
    find_fields,
    latest_start,
    parse_index,
)
from weather_forecaster.regrid import Regridder

# a 5 degree grid sent the way ECMWF sends its own: north to south, longitudes from 180
SOURCE_LAT = np.linspace(90, -90, 37)
SOURCE_LON = np.mod(180 + 5 * np.arange(72), 360)
TARGET_LAT = np.array([-67.5, -22.5, 22.5, 67.5])
TARGET_LON = np.array([0.0, 90.0, 180.0, 270.0])
CHANNELS = [Channel("geopotential", 500), Channel("2m_temperature"), Channel("temperature", 850)]
START = np.datetime64("2026-12-08T00", "h")


def grib(values: np.ndarray) -> bytes:
    """One GRIB message holding values on the source grid, stored without rounding."""
    handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    for key, value in {
        "Ni": len(SOURCE_LON),
        "Nj": len(SOURCE_LAT),
        "latitudeOfFirstGridPointInDegrees": 90.0,
        "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfFirstGridPointInDegrees": 180.0,
        "longitudeOfLastGridPointInDegrees": 175.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "packingType": "grid_ieee",
    }.items():
        eccodes.codes_set(handle, key, value)
    eccodes.codes_set_values(handle, values.ravel())
    message = eccodes.codes_get_message(handle)
    eccodes.codes_release(handle)
    return message


def field(seed: float) -> np.ndarray:
    lat, lon = np.meshgrid(SOURCE_LAT, SOURCE_LON, indexing="ij")
    return seed + np.cos(np.deg2rad(lat)) * np.sin(np.deg2rad(lon) + seed)


class Server:
    """Serves a fake step 0 file and its index, like data.ecmwf.int, and records requests."""

    def __init__(self, published=(START,)):
        entries = [  # the order and the extra fields are deliberate
            ("t", "pl", "850", 3.0),
            ("z", "sfc", None, 9.0),  # the height of the ground, not geopotential at 500 hPa
            ("2t", "sfc", None, 2.0),
            ("z", "pl", "500", 1.0),
            ("z", "pl", "700", 7.0),
        ]
        blob, lines = io.BytesIO(), []
        for param, levtype, level, seed in entries:
            message = grib(field(seed))
            entry = {"param": param, "levtype": levtype, "_offset": blob.tell()}
            entry |= {"_length": len(message)} | ({"levelist": level} if level else {})
            lines.append(json.dumps(entry))
            blob.write(message)
        self.file, self.index = blob.getvalue(), "\n".join(lines) + "\n"
        self.published = {file_url(start) for start in published}
        self.requests = []

    def __call__(self, url, byte_range=None):
        self.requests.append((url, byte_range))
        base, _, extension = url.rpartition(".")
        if base not in self.published:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if extension == "index":
            return self.index.encode()
        return self.file[byte_range[0] : byte_range[1] + 1]


def test_file_url_names_the_day_and_hour():
    assert file_url(START).endswith("/20261208/00z/ifs/0p25/oper/20261208000000-0h-oper-fc")


def test_fields_are_found_by_level_type_and_level():
    found = find_fields(parse_index(Server().index), CHANNELS)
    assert [(entry["param"], entry.get("levelist")) for entry in found] == [
        ("z", "500"),
        ("2t", None),
        ("t", "850"),
    ]


def test_a_missing_field_is_named():
    with pytest.raises(ValueError, match="specific_humidity_700"):
        find_fields(parse_index(Server().index), [Channel("specific_humidity", 700)])


def test_decode_returns_the_grid_and_the_values():
    latitude, longitude, values = decode(grib(field(1.0)))
    np.testing.assert_allclose(latitude, SOURCE_LAT)
    np.testing.assert_allclose(longitude, SOURCE_LON)
    np.testing.assert_allclose(values, field(1.0), rtol=1e-6)


def test_the_analysis_is_each_channel_regridded_in_order():
    server = Server()
    state = analysis(START, CHANNELS, TARGET_LAT, TARGET_LON, fetch=server)
    regrid = Regridder(SOURCE_LAT, SOURCE_LON, TARGET_LAT, TARGET_LON)
    assert state.shape == (3, 4, 4) and state.dtype == np.float32
    for c, seed in enumerate((1.0, 2.0, 3.0)):
        np.testing.assert_allclose(state[c], regrid(field(seed)), rtol=1e-6)
    # the index, then one byte range per field, and nothing else
    assert len(server.requests) == 1 + len(CHANNELS)
    assert all(byte_range for _, byte_range in server.requests[1:])


def test_the_latest_start_falls_back_to_the_day_before():
    server = Server(published=[START - np.timedelta64(24, "h")])
    start, index = latest_start(np.datetime64("2026-12-08T05:30"), fetch=server)
    assert start == START - np.timedelta64(24, "h") and len(index) == 5


def test_no_published_analysis_is_an_error():
    with pytest.raises(RuntimeError, match="no analysis"):
        latest_start(np.datetime64("2027-01-01T05"), fetch=Server())
