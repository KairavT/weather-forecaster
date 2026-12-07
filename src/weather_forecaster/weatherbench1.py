"""The original WeatherBench data, for checking scores against the published ones.

The WeatherBench paper (Rasp et al. 2020) scored on ERA5 interpolated down to 5.625 degrees
from the nearest points of the fine grid (bilinear regridding). This repo uses the WeatherBench
2 copy, which instead averages each coarse cell over the fine grid (conservative regridding).
Both versions sit on the same 64 x 32 grid, so the same code can score both.

The original files are hourly netCDF files, one per year, zipped per field. This module
downloads them and keeps every 6th hour in the same layout as era5.download, so LocalERA5 and
every script read them unchanged.
"""

from __future__ import annotations

import io
import json
import re
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import h5py
import numpy as np

from weather_forecaster.era5 import STEP_HOURS

BASE_URL = "https://dataserv.ub.tum.de/public.php/dav/files/m1524895/5.625deg"
# the fields the paper scores its baselines on, each a folder and zip of the same name
FIELDS = ("geopotential_500", "temperature_850", "2m_temperature")
YEARS = (1979, 2018)
_TLS = ssl.create_default_context(cafile=certifi.where())


def zip_url(field: str) -> str:
    return f"{BASE_URL}/{field}/{field}_5.625deg.zip"


def fetch(url: str, path: Path, log=print) -> None:
    """Download url to path. A partial download left by an earlier run is continued."""
    if path.exists():
        return
    part = path.with_name(path.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), context=_TLS
    ) as response:
        resumed = bool(done) and response.status == 206
        done = done if resumed else 0  # a server that ignores the range sends the whole file
        total = done + int(response.headers["Content-Length"])
        reported = 10 * done // total
        with part.open("ab" if resumed else "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if 10 * done // total > reported:
                    reported = 10 * done // total
                    log(f"  {path.name}: {10 * reported}% of {total / 2**30:.2f} GB")
    if part.stat().st_size != total:
        raise OSError(f"{url} stopped early; run again to continue the download")
    part.rename(path)


def read_year(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Times, field (time, latitude, longitude), latitude and longitude of one yearly file."""
    with h5py.File(io.BytesIO(data), "r") as file:
        fields = [name for name, item in file.items() if getattr(item, "ndim", 0) == 3]
        if len(fields) != 1:
            raise ValueError(f"expected one field per file, found {fields}")
        units = file["time"].attrs["units"]
        units = units.decode() if isinstance(units, bytes) else str(units)
        match = re.fullmatch(r"hours since (\d{4}-\d{2}-\d{2})(?: 00:00:00)?", units)
        if not match:
            raise ValueError(f"unexpected time units {units!r}")
        times = np.datetime64(match.group(1), "h") + file["time"][:].astype("timedelta64[h]")
        return times, file[fields[0]][:], file["lat"][:], file["lon"][:]


def convert(zips: dict[str, Path], out_dir: Path, years=YEARS, log=print) -> None:
    """Write every 6th hour of each zipped field into out_dir, laid out like era5.download.

    zips maps a channel name to the zip of its yearly files. Each year must start at midnight
    on 1 January and run to the end of the year without gaps, and every file must use the same
    grid, so the time axis and grid in meta.json hold for every channel. Channels converted by
    an earlier call into the same out_dir are kept.
    """
    start = np.datetime64(f"{years[0]}-01-01T00", "h")
    end = np.datetime64(f"{years[1] + 1}-01-01T00", "h")
    n_time = int((end - start) // np.timedelta64(STEP_HOURS, "h"))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = {
        "source": BASE_URL,
        "time_start": str(start),
        "time_step_hours": STEP_HOURS,
        "n_time": n_time,
        "latitude": None,
        "longitude": None,
        "channels": [],
    }
    if meta_path.exists():
        existing = json.loads(meta_path.read_text())
        if any(existing[key] != meta[key] for key in ("source", "time_start", "n_time")):
            raise ValueError(f"{out_dir} holds a different time range; use a new directory")
        meta = existing
    for name, path in zips.items():
        if name in meta["channels"]:
            meta["channels"].remove(name)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        output = None
        with zipfile.ZipFile(path) as archive:
            by_year = {}
            for member in archive.namelist():
                found = re.search(r"_(\d{4})_5\.625deg\.nc$", member)
                if found:
                    by_year[int(found.group(1))] = member
            for year in range(years[0], years[1] + 1):
                if year not in by_year:
                    raise ValueError(f"{path} has no file for {year}")
                times, field, latitude, longitude = read_year(archive.read(by_year[year]))
                expected = np.arange(
                    np.datetime64(f"{year}-01-01T00", "h"),
                    np.datetime64(f"{year + 1}-01-01T00", "h"),
                )
                if not np.array_equal(times, expected):
                    raise ValueError(f"{by_year[year]} does not hold every hour of {year}")
                if meta["latitude"] is None:
                    meta["latitude"], meta["longitude"] = latitude.tolist(), longitude.tolist()
                if latitude.tolist() != meta["latitude"] or longitude.tolist() != meta["longitude"]:
                    raise ValueError(f"{by_year[year]} is on a different grid")
                if np.isnan(field).any():
                    raise ValueError(f"{by_year[year]} has missing values")
                if output is None:
                    shape = (n_time, len(latitude), len(longitude))
                    output = np.lib.format.open_memmap(
                        out_dir / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape
                    )
                keep = (times - start) % np.timedelta64(STEP_HOURS, "h") == np.timedelta64(0, "h")
                first = int((times[keep][0] - start) // np.timedelta64(STEP_HOURS, "h"))
                output[first : first + keep.sum()] = field[keep]
                if year % 10 == 0 or year == years[1]:
                    log(f"  {name}: converted up to {year}")
        output.flush()
        del output
        # listed only once all of it is in, which is what LocalERA5 checks before reading it
        meta["channels"].append(name)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
