"""Score the stepper started from the operational analysis instead of ERA5.

    uv run python scripts/download.py --preset forecast --start 2017-01-01T00 \
        --end 2018-12-31T18 --out data/hres_t0_test --no-static --allow-missing --url \
        gs://weatherbench2/datasets/hres_t0/2016-2022-6h-64x32_equiangular_conservative.zarr
    uv run python scripts/score_operational_start.py --model runs/stepper/model.pt

The stepper learned from ERA5, but a live forecast has to start from the latest operational
analysis of the European weather centre, which is made with a newer version of its model and
is not the same. This scores forecasts over the test years started from that analysis, and
the same forecasts started from ERA5, both against ERA5. The difference is what starting from
live data costs. Time steps where the analysis is incomplete are skipped in both.

Like the live forecast, forecasts start at 00 UTC each day, unless --all-starts is given,
which takes four times as long.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from weather_forecaster import metrics
from weather_forecaster.era5 import STEP_HOURS, LocalERA5
from weather_forecaster.features import Forcings, static_maps
from weather_forecaster.stepper import lead_time_rmse, load_fields
from weather_forecaster.train import pick_device
from weather_forecaster.train_stepper import load_stepper

# short name -> (channel, decimals to print) for the fields WeatherBench reports
HEADLINE = {
    "Z500": ("geopotential_500", 0),
    "T850": ("temperature_850", 2),
    "T2M": ("2m_temperature", 2),
}
PRINT_DAYS = (1, 3, 5, 10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score forecasts started from the analysis.")
    parser.add_argument("--model", type=Path, required=True, help="model.pt from a stepper run")
    parser.add_argument("--operational", type=Path, default=Path("data/hres_t0_test"))
    parser.add_argument("--truth", type=Path, default=Path("data/era5_forecast_test"))
    parser.add_argument("--out", type=Path, default=Path("results/live/operational_start.json"))
    parser.add_argument("--lead-days", type=int, default=10)
    parser.add_argument("--all-starts", action="store_true", help="start every 6 hours")
    args = parser.parse_args()

    device = pick_device()
    result, config = load_stepper(args.model, device=str(device))
    truth_data, operational_data = LocalERA5(args.truth), LocalERA5(args.operational)
    period = truth_data.period(*config.test)
    if not np.array_equal(
        operational_data.times[operational_data.period(*config.test)], truth_data.times[period]
    ):
        raise SystemExit("the two datasets have different time steps")

    truth, _ = load_fields(truth_data, config.channels, *config.test, result.scales)
    operational, _ = load_fields(operational_data, config.channels, *config.test, result.scales)
    complete = np.isfinite(operational).all(axis=(1, 2, 3))
    usable = complete[:-1].copy()
    if not args.all_starts:
        usable &= truth_data.times[period][:-1].astype("datetime64[h]").astype(int) % 24 == 0
    starts = torch.from_numpy(np.flatnonzero(usable))
    forcings = Forcings(
        truth_data.times[period],
        truth_data.longitude,
        static_maps(truth_data, config.static),
        device,
    )
    steps = args.lead_days * 24 // STEP_HOURS
    truth, operational = torch.from_numpy(truth), torch.from_numpy(operational)

    def score(initial: torch.Tensor) -> dict[str, list[float]]:
        rmse = lead_time_rmse(
            result.stepper,
            truth,
            forcings,
            result.scales,
            truth_data.latitude,
            steps,
            initial=initial,
            starts=starts,
            half_precision=device.type == "cuda",
        )
        return {name: rmse[:, c].tolist() for c, name in enumerate(config.channels)}

    from_era5, from_operational = score(truth), score(operational)
    # how far apart the two starting states are, in the same units as the scores
    std = result.scales.std.astype(np.float64)
    start_difference = {
        name: float(
            np.sqrt(
                metrics.spatial_mse(
                    operational[starts, c].numpy(), truth[starts, c].numpy(), truth_data.latitude
                ).mean()
            )
            * std[c]
        )
        for c, name in enumerate(config.channels)
    }

    print(f"{len(starts)} forecasts, {int((~complete).sum())} incomplete time steps skipped")
    print("lead    " + "  ".join(f"{short:>17}" for short in HEADLINE))
    print("        " + "  ".join(f"{'ERA5':>8} {'analysis':>8}" for _ in HEADLINE))
    for days in (days for days in PRINT_DAYS if days <= args.lead_days):
        k = days * 24 // STEP_HOURS - 1
        row = "  ".join(
            f"{from_era5[channel][k]:8.{decimals}f} {from_operational[channel][k]:8.{decimals}f}"
            for channel, decimals in HEADLINE.values()
        )
        print(f"{days:2d} d    {row}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "forecasts": len(starts),
        "start_hours_utc": "all" if args.all_starts else [0],
        "skipped_time_steps": int((~complete).sum()),
        "lead_hours": [STEP_HOURS * (k + 1) for k in range(steps)],
        "start_difference": start_difference,
        "from_era5": from_era5,
        "from_operational": from_operational,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
