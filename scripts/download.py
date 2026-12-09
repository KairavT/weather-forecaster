"""Download ERA5 channels from the public WeatherBench 2 bucket.

    uv run python scripts/download.py --preset baselines

Other stores in the bucket with the same layout work too, such as the starting states of the
European weather centre's operational forecasts:

    uv run python scripts/download.py --preset forecast --start 2017-01-01T00 \
        --end 2018-12-31T18 --out data/hres_t0_test --no-static --allow-missing --url \
        gs://weatherbench2/datasets/hres_t0/2016-2022-6h-64x32_equiangular_conservative.zarr

Safe to interrupt: finished blocks are skipped when the command is run again.
"""

import argparse
from pathlib import Path

from weather_forecaster.era5 import PRESETS, REMOTE_URL, STATIC_FIELDS, download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ERA5 channels for local use.")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="baselines",
        help="baselines is 3 fields (1.5 GB), forecast is 23 fields (about 12 GB)",
    )
    parser.add_argument("--start", default="1979-01-01T00", help="first time step, inclusive")
    parser.add_argument("--end", default="2020-12-31T18", help="last time step, inclusive")
    parser.add_argument("--out", type=Path, default=Path("data/era5_64x32"))
    parser.add_argument("--url", default=REMOTE_URL, help="the Zarr store to download from")
    parser.add_argument("--no-static", action="store_true", help="skip the fixed maps")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="keep missing values as NaN instead of stopping",
    )
    args = parser.parse_args()
    download(
        PRESETS[args.preset],
        args.start,
        args.end,
        args.out,
        static=[] if args.no_static else STATIC_FIELDS.get(args.preset, []),
        url=args.url,
        allow_missing=args.allow_missing,
    )


if __name__ == "__main__":
    main()
