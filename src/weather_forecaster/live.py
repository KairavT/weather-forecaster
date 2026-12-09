"""The stepper as a live forecast: from today's analysis out to 10 days, keeping score as it goes.

Every day the forecast starts from the 00 UTC analysis. The daily maps of the scored fields are
kept for 10 days. Once a day's analysis comes in, every kept forecast that reaches that day is
scored against it, so the live forecast builds up a record of how good it really is.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from weather_forecaster import baselines, metrics
from weather_forecaster.era5 import STEP_HOURS
from weather_forecaster.features import Forcings, static_maps
from weather_forecaster.stepper import precision, rollout
from weather_forecaster.train_stepper import StepperConfig, StepperResult, load_stepper

LEAD_DAYS = list(range(1, 11))
STEPS_PER_DAY = 24 // STEP_HOURS
# short name -> channel, for the fields WeatherBench scores, which are the ones kept and scored
SCORED = {"Z500": "geopotential_500", "T850": "temperature_850", "T2M": "2m_temperature"}


@dataclass
class LiveModel:
    """The trained stepper with the fixed maps and the usual weather it is drawn against."""

    result: StepperResult
    config: StepperConfig
    latitude: np.ndarray
    longitude: np.ndarray
    maps: dict[str, np.ndarray]
    usual: np.ndarray  # (week, scored field, latitude, longitude), indexed by ISO week

    def static(self, name: str) -> np.ndarray:
        """A fixed map, read the same way as from downloaded data."""
        return self.maps[name]


def load_live(directory: Path, device: str = "cpu") -> LiveModel:
    """Load models/ as written by scripts/pack_live_model.py."""
    result, config = load_stepper(directory / "stepper.pt", device=device)
    with np.load(directory / "maps.npz") as saved:
        if list(saved["usual_fields"]) != list(SCORED):
            raise ValueError("maps.npz holds the usual weather of other fields")
        return LiveModel(
            result,
            config,
            saved["latitude"],
            saved["longitude"],
            {name: saved[name] for name in config.static},
            saved["usual"],
        )


def check_state(model: LiveModel, state: np.ndarray) -> None:
    """Refuse a starting state that looks nothing like the training data.

    A field in the wrong units or upside down would still give a forecast, just a wrong one.
    Measured against the training data, every field should average within a few standard
    deviations of its usual value and vary about as much as usual.
    """
    if not np.isfinite(state).all():
        raise ValueError("the starting state has missing values")
    scales = model.result.scales
    normalized = (state - scales.mean[:, None, None]) / scales.std[:, None, None]
    for c, name in enumerate(model.config.channels):
        mean, spread = float(normalized[c].mean()), float(normalized[c].std())
        if abs(mean) > 3 or not 0.2 < spread < 5:
            raise ValueError(f"{name} looks wrong: mean {mean:+.2f} and spread {spread:.2f}")


@torch.no_grad()
def forecast(model: LiveModel, state: np.ndarray, start: np.datetime64, steps: int) -> np.ndarray:
    """The forecast from state at start: (steps, channel, latitude, longitude) in real units."""
    stepper = model.result.stepper.eval()
    device = stepper.step_scale.device
    scales = model.result.scales
    mean, std = scales.mean[:, None, None], scales.std[:, None, None]
    times = np.datetime64(start, "h") + np.timedelta64(STEP_HOURS, "h") * np.arange(steps)
    forcings = Forcings(times, model.longitude, static_maps(model, model.config.static), device)
    first = torch.from_numpy(((state - mean) / std).astype(np.float32))[None].to(device)
    with precision(device, device.type == "cuda"):
        states = [
            step[0].float().cpu().numpy()
            for step in rollout(stepper, first, forcings, torch.tensor([0]), steps)
        ]
    return np.stack(states) * std + mean


def daily(model: LiveModel, steps: np.ndarray) -> np.ndarray:
    """The scored fields once a day from the forecast: (lead day, scored field, lat, lon)."""
    channels = [model.config.channels.index(channel) for channel in SCORED.values()]
    rows = [days * STEPS_PER_DAY - 1 for days in LEAD_DAYS]
    return steps[rows][:, channels].astype(np.float32)


def usual(model: LiveModel, times: np.ndarray) -> np.ndarray:
    """The usual weather at each time for its week of the year: (time, scored field, lat, lon)."""
    return model.usual[baselines.iso_week(np.asarray(times))]


def archive_path(directory: Path, start: np.datetime64) -> Path:
    return directory / f"{np.datetime64(start, 'h').astype(object):%Y-%m-%dT%H}.npz"


def save_forecast(directory: Path, start: np.datetime64, fields: np.ndarray) -> Path:
    """Keep a forecast's daily fields to score them once the days they forecast arrive."""
    directory.mkdir(parents=True, exist_ok=True)
    path = archive_path(directory, start)
    np.savez_compressed(path, start=str(np.datetime64(start, "h")), fields=fields)
    return path


def load_archive(directory: Path) -> dict[np.datetime64, np.ndarray]:
    """Every kept forecast, by the time it started."""
    archive = {}
    for path in sorted(directory.glob("*.npz")):
        with np.load(path) as saved:
            archive[np.datetime64(str(saved["start"]), "h")] = saved["fields"]
    return archive


def score_archive(
    archive: dict[np.datetime64, np.ndarray],
    start: np.datetime64,
    analysis: np.ndarray,
    latitude: np.ndarray,
) -> list[dict]:
    """Score every kept forecast that reaches start against the analysis at start.

    analysis holds the scored fields, (scored field, latitude, longitude). Each record gives
    one forecast's RMSE on each scored field at one lead time.
    """
    records = []
    for started, fields in sorted(archive.items()):
        hours = int((np.datetime64(start, "h") - started) / np.timedelta64(1, "h"))
        if hours <= 0 or hours % 24 or hours // 24 not in LEAD_DAYS:
            continue
        days = hours // 24
        record = {"start": str(started), "lead_days": days}
        for f, short in enumerate(SCORED):
            record[short] = metrics.rmse(fields[days - 1, f], analysis[f], latitude)
        records.append(record)
    return records


def merge_scores(scores: list[dict], new: list[dict]) -> list[dict]:
    """Add new records, replacing any for the same forecast and lead time."""
    merged = {(record["start"], record["lead_days"]): record for record in scores + new}
    return [merged[key] for key in sorted(merged)]


def prune(directory: Path, start: np.datetime64) -> None:
    """Delete kept forecasts too old to reach any day after start."""
    for started in load_archive(directory):
        if np.datetime64(start, "h") - started >= np.timedelta64(24 * LEAD_DAYS[-1], "h"):
            archive_path(directory, started).unlink()


def summary(scores: list[dict]) -> dict[int, dict[str, float]]:
    """RMSE over all scored forecasts at each lead time, with how many there are.

    As in the benchmark, the squared errors are averaged first and the root is taken last.
    """
    table = {}
    for days in LEAD_DAYS:
        records = [record for record in scores if record["lead_days"] == days]
        if records:
            table[days] = {"forecasts": len(records)} | {
                short: float(np.sqrt(np.mean([record[short] ** 2 for record in records])))
                for short in SCORED
            }
    return table
