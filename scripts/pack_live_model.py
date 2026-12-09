"""Put everything the live forecast needs into models/, so it runs without the training data.

    uv run python scripts/pack_live_model.py --model runs/stepper/model.pt

models/stepper.pt is the trained stepper, copied unchanged. models/maps.npz holds the model's
grid, the two fixed maps it reads (where the land is and how high the ground is), and the usual
weather at 00 UTC for each week of the year, which the forecast maps are drawn against.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from weather_forecaster import baselines
from weather_forecaster.era5 import STATIC_FIELDS, LocalERA5
from weather_forecaster.live import SCORED

# the usual weather is averaged over the same years as the baselines
USUAL = ("1979-01-01T00", "2016-12-31T18")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack the files the live forecast needs.")
    parser.add_argument("--model", type=Path, required=True, help="model.pt from a stepper run")
    parser.add_argument("--maps", type=Path, default=Path("data/era5_forecast_test"))
    parser.add_argument("--usual", type=Path, default=Path("data/era5_64x32"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()

    grid, climate = LocalERA5(args.maps), LocalERA5(args.usual)
    years = climate.period(*USUAL)
    times = climate.times[years]
    # the live forecast starts at 00 UTC, so its daily lead times are all at 00 UTC too
    midnight = times.astype("datetime64[h]").astype(np.int64) % 24 == 0
    usual = np.stack(
        [
            baselines.weekly_climatology(
                np.asarray(climate.channel(channel)[years])[midnight], times[midnight]
            )
            for channel in SCORED.values()
        ],
        axis=1,
    ).astype(np.float32)

    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.model, args.out / "stepper.pt")
    np.savez(
        args.out / "maps.npz",
        latitude=grid.latitude,
        longitude=grid.longitude,
        usual=usual,
        usual_fields=np.array(list(SCORED)),
        **{name: grid.static(name) for name in STATIC_FIELDS["forecast"]},
    )
    print(f"wrote {args.out / 'stepper.pt'} and {args.out / 'maps.npz'}")


if __name__ == "__main__":
    main()
