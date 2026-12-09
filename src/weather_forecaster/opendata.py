"""The latest analysis of the European weather centre, from its free open data.

ECMWF publishes its operational forecasts under a CC BY 4.0 licence as GRIB files on a 0.25
degree grid at data.ecmwf.int. Step 0 of a forecast is the analysis it starts from: the
centre's best estimate of the atmosphere at that moment. Every file comes with an index that
gives each field's position in it, so only the fields the stepper reads are downloaded, about
15 MB. They are decoded and regridded to the model's grid the same way as the training data.
"""

from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable

import certifi
import eccodes
import numpy as np

from weather_forecaster.era5 import Channel
from weather_forecaster.regrid import Regridder

BASE_URL = "https://data.ecmwf.int/forecasts"
# the stepper's variable names -> the short names in ECMWF's files
PARAMETERS = {
    "geopotential": "z",
    "temperature": "t",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "specific_humidity": "q",
    "2m_temperature": "2t",
    "10m_u_component_of_wind": "10u",
    "10m_v_component_of_wind": "10v",
    "mean_sea_level_pressure": "msl",
}
DAYS_KEPT = 4  # how far back the open data server keeps forecasts

# fetch(url, byte_range) returns the bytes at url, or the inclusive byte range of them
Fetch = Callable[[str, tuple[int, int] | None], bytes]


def get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    """Download url, or one byte range of it. Raises urllib.error.HTTPError if it is missing."""
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    request = urllib.request.Request(url, headers=headers)
    # some Python builds on macOS ship without root certificates, so use certifi's
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, context=context, timeout=120) as response:
        data = response.read()
    if byte_range and len(data) != byte_range[1] - byte_range[0] + 1:
        raise OSError(f"{url} sent {len(data)} bytes for range {byte_range}")
    return data


def file_url(start: np.datetime64) -> str:
    """URL of the step 0 file of the forecast from start, without its extension."""
    time = np.datetime64(start, "h").astype(object)
    day = f"{time:%Y%m%d}"
    return f"{BASE_URL}/{day}/{time:%H}z/ifs/0p25/oper/{day}{time:%H}0000-0h-oper-fc"


def parse_index(text: str) -> list[dict]:
    """The entries of an index file: one JSON object per line, one line per field."""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def find_fields(index: list[dict], channels: list[Channel]) -> list[dict]:
    """The index entry of each channel, in the same order."""
    entries = {}
    for entry in index:
        level = entry.get("levelist") if entry.get("levtype") == "pl" else None
        if entry.get("levtype") in ("pl", "sfc"):
            entries[(entry["param"], level)] = entry
    found, missing = [], []
    for channel in channels:
        key = (
            PARAMETERS.get(channel.variable),
            None if channel.level is None else str(channel.level),
        )
        if key in entries:
            found.append(entries[key])
        else:
            missing.append(channel.name)
    if missing:
        raise ValueError(f"the open data has no {', '.join(missing)}")
    return found


def decode(message: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(latitude, longitude, values) of one GRIB message on a regular latitude-longitude grid.

    values has shape (latitude, longitude), in the order the coordinates are listed.
    """
    handle = eccodes.codes_new_from_message(message)
    try:
        if eccodes.codes_get(handle, "gridType") != "regular_ll":
            raise ValueError("expected a regular latitude-longitude grid")
        if eccodes.codes_get(handle, "bitmapPresent"):
            raise ValueError("the field has missing values")
        if eccodes.codes_get(handle, "jPointsAreConsecutive") or eccodes.codes_get(
            handle, "iScansNegatively"
        ):
            raise ValueError("unexpected scanning order")
        ni, nj = eccodes.codes_get(handle, "Ni"), eccodes.codes_get(handle, "Nj")
        latitude = np.linspace(
            eccodes.codes_get(handle, "latitudeOfFirstGridPointInDegrees"),
            eccodes.codes_get(handle, "latitudeOfLastGridPointInDegrees"),
            nj,
        )
        longitude = eccodes.codes_get(
            handle, "longitudeOfFirstGridPointInDegrees"
        ) + eccodes.codes_get(handle, "iDirectionIncrementInDegrees") * np.arange(ni)
        values = eccodes.codes_get_values(handle).reshape(nj, ni)
    finally:
        eccodes.codes_release(handle)
    return latitude, np.mod(longitude, 360), values


def latest_start(now: np.datetime64, fetch: Fetch = get) -> tuple[np.datetime64, list[dict]]:
    """The most recent 00 UTC analysis that is already published, and its index.

    The analysis is published some hours after the time it describes, so today's may not be
    out yet. Earlier days are tried until one is found.
    """
    today = np.datetime64(now, "D")
    for days_back in range(DAYS_KEPT):
        start = (today - np.timedelta64(days_back, "D")).astype("datetime64[h]")
        try:
            text = fetch(file_url(start) + ".index", None).decode()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                continue
            raise
        return start, parse_index(text)
    raise RuntimeError(f"no analysis published in the {DAYS_KEPT} days up to {today}")


def analysis(
    start: np.datetime64,
    channels: list[Channel],
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    index: list[dict] | None = None,
    fetch: Fetch = get,
) -> np.ndarray:
    """The analysis at start on the model's grid: (channel, latitude, longitude) float32.

    Pass index when it has already been read, to save downloading it again.
    """
    url = file_url(start)
    if index is None:
        index = parse_index(fetch(url + ".index", None).decode())
    state = np.empty((len(channels), len(latitude), len(longitude)), dtype=np.float32)
    regrid, grid = None, None
    for c, entry in enumerate(find_fields(index, channels)):
        first = int(entry["_offset"])
        message = fetch(url + ".grib2", (first, first + int(entry["_length"]) - 1))
        source_latitude, source_longitude, values = decode(message)
        if regrid is None:
            regrid = Regridder(source_latitude, source_longitude, latitude, longitude)
            grid = (source_latitude, source_longitude)
        elif not (
            np.array_equal(grid[0], source_latitude) and np.array_equal(grid[1], source_longitude)
        ):
            raise ValueError("the fields are not all on the same grid")
        state[c] = regrid(values)
    return state
