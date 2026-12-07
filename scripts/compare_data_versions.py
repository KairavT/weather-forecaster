"""Compare the two versions of the 5.625 degree data on the test years.

    uv run python scripts/compare_data_versions.py

The original WeatherBench data was made by interpolating between the nearest points of the
fine grid, the WeatherBench 2 data by averaging over each coarse cell. Averaging smooths away
detail smaller than a cell, and smoother maps are easier to forecast. This measures how far
apart the two versions are and how much of each field's variance sits at small scales.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from weather_forecaster import metrics
from weather_forecaster.era5 import LocalERA5

TEST = ("2017-01-01T00", "2018-12-31T18")
FIELDS = {"Z500": "geopotential_500", "T850": "temperature_850", "T2M": "2m_temperature"}
LARGE = slice(1, 5)  # waves going round the globe 1 to 4 times
SMALL = slice(16, None)  # 16 to 32 times, about 2,500 km long or shorter at the equator


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the two versions of the data.")
    parser.add_argument("--new", type=Path, default=Path("data/era5_64x32"))
    parser.add_argument("--old", type=Path, default=Path("data/weatherbench1"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/weatherbench1/data_versions.json")
    )
    args = parser.parse_args()

    new, old = LocalERA5(args.new), LocalERA5(args.old)
    if not np.allclose(new.latitude, old.latitude) or not np.allclose(new.longitude, old.longitude):
        raise SystemExit("the two versions are on different grids")
    results = {}
    print("field   difference   large-scale variance   small-scale variance   (original / new)")
    for short, channel in FIELDS.items():
        a = np.asarray(new.channel(channel)[new.period(*TEST)])
        b = np.asarray(old.channel(channel)[old.period(*TEST)])
        if len(a) != len(b):
            raise SystemExit("the two versions cover different times")
        power_new = metrics.zonal_power(a, new.latitude)
        power_old = metrics.zonal_power(b, old.latitude)
        results[short] = {
            "rms_difference": metrics.rmse(b, a, new.latitude),
            "large_scale_ratio": float(power_old[LARGE].sum() / power_new[LARGE].sum()),
            "small_scale_ratio": float(power_old[SMALL].sum() / power_new[SMALL].sum()),
            "power_ratio_by_wavenumber": (power_old[1:] / power_new[1:]).tolist(),
        }
        entry = results[short]
        print(
            f"{short:5}  {entry['rms_difference']:10.3f}   {entry['large_scale_ratio']:20.3f}"
            f"   {entry['small_scale_ratio']:20.3f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
