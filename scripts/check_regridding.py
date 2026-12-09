"""Check the regridding against the 64 x 32 ERA5 the stepper trained on.

    uv run python scripts/check_regridding.py

The live forecast starts from data on a 0.25 degree grid and regrids it to the model's grid.
That only works if the result looks like the training data. WeatherBench 2 keeps ERA5 on both
grids, so this script takes one time step of the 0.25 degree ERA5 (about 220 MB), regrids
every field the stepper reads, and compares it with the 64 x 32 copy downloaded for the test
years.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from weather_forecaster.era5 import PRESETS, STATIC_FIELDS, LocalERA5, open_remote, remote_times
from weather_forecaster.regrid import Regridder

FINE_URL = (
    "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
)


def compare(regridded: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """How far the regridded field is from the reference, also as a share of its spread."""
    difference = regridded - reference.astype(np.float64)
    rms = float(np.sqrt(np.mean(difference**2)))
    return {
        "rms_difference": rms,
        "max_difference": float(np.abs(difference).max()),
        "relative_rms_difference": rms / float(reference.std()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the regridding against WeatherBench 2.")
    parser.add_argument("--time", default="2018-01-01T00", help="a time step of the test years")
    parser.add_argument("--coarse", type=Path, default=Path("data/era5_forecast_test"))
    parser.add_argument("--out", type=Path, default=Path("results/live/regridding.json"))
    args = parser.parse_args()

    coarse = LocalERA5(args.coarse)
    found = np.flatnonzero(coarse.times == np.datetime64(args.time, "h"))
    if len(found) == 0:
        raise SystemExit(f"{args.time} is not in {args.coarse}")
    t = int(found[0])

    fine = open_remote(FINE_URL)
    i = int(np.flatnonzero(remote_times(fine) == np.datetime64(args.time, "h"))[0])
    regrid = Regridder(fine["latitude"][:], fine["longitude"][:], coarse.latitude, coarse.longitude)
    levels = [int(level) for level in fine["level"][:]]

    results = {}
    by_variable: dict[str, list] = {}
    for channel in PRESETS["forecast"]:
        by_variable.setdefault(channel.variable, []).append(channel)
    for variable, channels in by_variable.items():
        array = fine[variable]
        dims = list(array.attrs["_ARRAY_DIMENSIONS"])
        if dims[-2:] != ["latitude", "longitude"]:
            raise SystemExit(f"{variable} is not stored as (..., latitude, longitude)")
        data = array[i]
        for channel in channels:
            field = data if channel.level is None else data[levels.index(channel.level)]
            results[channel.name] = compare(regrid(field), coarse.channel(channel.name)[t])
            print(f"{channel.name:28s} {results[channel.name]['relative_rms_difference']:.2e}")
    for name in STATIC_FIELDS["forecast"]:
        results[name] = compare(regrid(fine[name][:]), coarse.static(name))
        print(f"{name:28s} {results[name]['relative_rms_difference']:.2e}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"time": args.time, "fields": results}, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
