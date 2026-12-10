"""Measure how much warmer or colder each forecast city usually is than the stepper's grid there.

    caffeinate -i uv run python scripts/city_climate.py

Reads WeatherBench 2's ERA5 climatology on the 0.25 degree grid, the average temperature 2 m
above the ground over 1990 to 2019 for every day of the year at 00, 06, 12 and 18 UTC. Only the
middle day of each ISO week is read, about 2.6 GB in all, and nothing large is kept.

For each forecast city in models/cities.json, it keeps the city's own usual temperature, read
between the four nearest 0.25 degree points, and the usual temperature of the stepper's grid
there: the same field regridded to 5.625 degrees, the way the training data was made, then read
between the four nearest coarse points. The live forecast adds the difference to the stepper's
temperature at each city. Writes models/city_climate.npz, and results/live/city_climate.json
with how big the differences are.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from weather_forecaster.cities import HOURS, city_and_area
from weather_forecaster.era5 import open_remote
from weather_forecaster.regrid import Points, Regridder

CLIMATOLOGY_URL = "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_1440x721.zarr"
WEEKS = range(1, 54)  # ISO weeks; index 0 is left unused, as in the other usual weather
# cities differing from their grid area by more than these many kelvin, on average, are counted
REPORTED_K = [1, 2, 3, 5]


def middle_day(week: int) -> int:
    """Day of the year in the middle of an ISO week, which falls inside that week in every year."""
    return min(7 * week - 3, 365)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure each city's usual temperature.")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--url", default=CLIMATOLOGY_URL)
    parser.add_argument("--results", type=Path, default=Path("results/live/city_climate.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cities = json.loads((args.models / "cities.json").read_text())["cities"]
    latitude = np.array([city["latitude"] for city in cities])
    longitude = np.array([city["longitude"] for city in cities])
    with np.load(args.models / "maps.npz") as maps:
        grid_latitude, grid_longitude = maps["latitude"], maps["longitude"]

    remote = open_remote(args.url)
    if list(remote["hour"][:]) != HOURS:
        raise ValueError("the climatology keeps other hours of the day")
    fine_latitude, fine_longitude = remote["latitude"][:], remote["longitude"][:]
    temperature = remote["2m_temperature"]
    days = list(remote["dayofyear"][:])
    city = Points(fine_latitude, fine_longitude, latitude, longitude)
    regridder = Regridder(fine_latitude, fine_longitude, grid_latitude, grid_longitude)
    area = Points(grid_latitude, grid_longitude, latitude, longitude)

    def read(week: int) -> tuple[np.ndarray, np.ndarray]:
        field = np.asarray(temperature[:, days.index(middle_day(week))], dtype=np.float64)
        if not np.isfinite(field).all():
            raise ValueError(f"the climatology has missing values in week {week}")
        return city_and_area(field, city, regridder, area)

    usual = np.full((54, len(HOURS), len(cities)), np.nan, dtype=np.float32)
    area_usual = np.full_like(usual, np.nan)
    with ThreadPoolExecutor(args.workers) as pool:
        for week, (own, around) in zip(WEEKS, pool.map(read, WEEKS), strict=True):
            usual[week], area_usual[week] = own, around
            print(f"week {week} read", flush=True)

    np.savez_compressed(
        args.models / "city_climate.npz",
        usual=usual,
        area_usual=area_usual,
        hours=np.array(HOURS),
        days=np.array([0] + [middle_day(week) for week in WEEKS]),
        source=np.array(args.url),
    )

    difference = (usual - area_usual)[1:].astype(np.float64)  # (week, hour, city)
    yearly = difference.mean(axis=(0, 1))
    order = np.argsort(yearly)

    def named(i: int) -> dict:
        return {
            "city": f"{cities[i]['name']}, {cities[i]['country']}",
            "kelvin": round(float(yearly[i]), 2),
        }

    report = {
        "source": args.url,
        "cities": len(cities),
        "mean_absolute_difference_k": float(np.abs(difference).mean()),
        "mean_absolute_yearly_difference_k": float(np.abs(yearly).mean()),
        "share_of_cities_with_yearly_difference_over_k": {
            str(limit): float((np.abs(yearly) > limit).mean()) for limit in REPORTED_K
        },
        "largest_difference_k": float(np.abs(difference).max()),
        "colder_than_area": [named(i) for i in order[:5]],
        "warmer_than_area": [named(i) for i in order[::-1][:5]],
    }
    args.results.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
