"""Download the original WeatherBench data for the three fields its paper scores baselines on.

    uv run python scripts/download_weatherbench1.py
    uv run python scripts/baselines.py --data data/weatherbench1 --out results/weatherbench1

This downloads about 5.7 GB, one zip at a time, and keeps every 6th hour from 1979 to 2018,
about 1.4 GB. Each zip is deleted once it has been read. An interrupted download continues
where it stopped when run again.
"""

import argparse
from pathlib import Path

from weather_forecaster.weatherbench1 import FIELDS, convert, fetch, zip_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the original WeatherBench data.")
    parser.add_argument("--out", type=Path, default=Path("data/weatherbench1"))
    parser.add_argument("--keep-zips", action="store_true", help="keep the zips after reading")
    args = parser.parse_args()

    zips = args.out / "zips"
    zips.mkdir(parents=True, exist_ok=True)
    for field in FIELDS:
        path = zips / f"{field}.zip"
        print(f"downloading {field}")
        fetch(zip_url(field), path)
        print(f"keeping every 6th hour of {field}")
        convert({field: path}, args.out)
        if not args.keep_zips:
            path.unlink()
    if not args.keep_zips:
        zips.rmdir()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
