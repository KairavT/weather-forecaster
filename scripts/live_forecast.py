"""Make today's live forecast and the web page that shows it.

    uv run python scripts/live_forecast.py --site site

Downloads the latest 00 UTC analysis from ECMWF's open data (about 15 MB), runs the stepper 10
days ahead on the CPU, and writes site/index.html with maps of Z500 and of the temperature 2 m
above the ground. The page also finds the forecast for the nearest city to any town, with
web/city.js, from site/cities.json, the forecast for every city in models/cities.json. The site
folder also keeps the last 10 days of forecasts. Each run scores the ones that reach today
against today's analysis and adds the scores to site/scores.json.

A GitHub Actions workflow (.github/workflows/live.yml) runs this every day and publishes the
site folder to the gh-pages branch.
"""

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from weather_forecaster.cities import city_forecasts, load_cities
from weather_forecaster.era5 import PRESETS, STEP_HOURS
from weather_forecaster.live import (
    LEAD_DAYS,
    SCORED,
    STEPS_PER_DAY,
    check_state,
    daily,
    forecast,
    load_archive,
    load_live,
    merge_scores,
    prune,
    save_forecast,
    score_archive,
    summary,
    usual,
)
from weather_forecaster.opendata import analysis, latest_start
from weather_forecaster.plots import live_maps

REPO = "https://github.com/KairavT/weather-forecaster"
SHOWN_DAYS = [1, 2, 3, 5, 7, 10]
# short name -> (file, colour step, title, subtitle, scale label)
MAPS = {
    "Z500": (
        "z500.png",
        600,
        "Z500",
        (
            "Difference from the usual pattern for the week of the year. Blue is lower pressure "
            "than usual, red is higher."
        ),
        "Z500 difference from usual (m²/s²)",
    ),
    "T2M": (
        "t2m.png",
        2,
        "Temperature 2 m above the ground",
        (
            "Difference from the usual temperature at 00 UTC for the week of the year. Blue is "
            "colder than usual, red is warmer."
        ),
        "Temperature difference from usual (K)",
    ),
}
DECIMALS = {"Z500": 0, "T850": 2, "T2M": 2}


def reference_scores(results: Path) -> tuple[dict[int, dict[str, float]], str]:
    """What the stepper scored over the test years at each lead day, and where that comes from.

    The scores started from the operational analysis are the fairer comparison, because the
    live forecast starts from it too. Without them, the scores started from ERA5 are used.
    """
    operational = results / "live" / "operational_start.json"
    if operational.exists():
        saved = json.loads(operational.read_text())
        scores, hours = saved["from_operational"], saved["lead_hours"]
        source = "started from the operational analysis"
    else:
        saved = json.loads((results / "stepper.json").read_text())["stepper"]
        scores, hours = saved["test_rmse"], saved["lead_hours"]
        source = "started from ERA5"
    table = {
        days: {short: scores[channel][hours.index(24 * days)] for short, channel in SCORED.items()}
        for days in LEAD_DAYS
    }
    return table, source


def score_table(scores: list[dict], reference: dict[int, dict[str, float]]) -> str:
    live = summary(scores)
    if not live:
        return "<p>No forecast has reached its first day yet, so nothing is scored so far.</p>"
    head = "".join(f"<th>{short} live</th><th>{short} test years</th>" for short in SCORED)
    rows = []
    for days, row in live.items():
        cells = "".join(
            f"<td>{row[short]:,.{DECIMALS[short]}f}</td>"
            f"<td>{reference[days][short]:,.{DECIMALS[short]}f}</td>"
            for short in SCORED
        )
        rows.append(f"<tr><td>{days}</td><td>{row['forecasts']}</td>{cells}</tr>")
    return (
        '<div class="table-wrap">'
        f"<table><thead><tr><th>Lead (days)</th><th>Forecasts</th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weather Forecaster: global forecast from {start_short}</title>
<style>
body {{ margin: 0; background: #fcfcfb; color: #0b0b0b;
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; line-height: 1.5; }}
main {{ max-width: 1000px; margin: 0 auto; padding: 32px 20px 48px; }}
h1 {{ font-size: 28px; margin: 0 0 8px; }}
h2 {{ font-size: 20px; margin: 40px 0 8px; }}
p {{ color: #52514e; max-width: 760px; }}
img {{ width: 100%; height: auto; margin: 16px 0; }}
table {{ border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 6px 12px; text-align: right; border-bottom: 1px solid #e1e0d9; }}
th {{ color: #52514e; font-weight: normal; }}
a {{ color: #2a78d6; }}
.small {{ font-size: 13px; color: #898781; }}
label {{ display: block; font-size: 14px; color: #52514e; margin-bottom: 4px; }}
.search {{ max-width: 440px; }}
.search input {{ width: 100%; box-sizing: border-box; font: inherit; padding: 8px 10px;
  border: 1px solid #c3c2b7; border-radius: 6px; background: #fff; }}
#suggestions {{ list-style: none; margin: 4px 0 0; padding: 0; }}
#suggestions button {{ display: block; width: 100%; text-align: left; font: inherit;
  padding: 6px 10px; border: 0; border-bottom: 1px solid #e1e0d9; background: #fff;
  cursor: pointer; }}
#suggestions button:hover, #suggestions button:focus {{ background: #eef4fc; outline: none; }}
.units {{ margin: 12px 0; }}
.units button {{ font: inherit; font-size: 13px; padding: 4px 10px; border: 1px solid #c3c2b7;
  background: #fff; cursor: pointer; }}
.units button[aria-pressed="true"] {{ background: #0b0b0b; border-color: #0b0b0b; color: #fff; }}
#city h3 {{ font-size: 18px; margin: 24px 0 4px; }}
#city h4 {{ font-size: 15px; margin: 24px 0 4px; }}
#city svg {{ display: block; width: 100%; height: auto; margin: 8px 0 16px; }}
#city svg text {{ font-size: 12px; fill: #52514e; }}
#city .grid {{ stroke: #e1e0d9; }}
#city .day {{ stroke: #c3c2b7; stroke-dasharray: 2 3; }}
#city .forecast {{ fill: none; stroke: #2a78d6; stroke-width: 2; }}
#city .usual {{ fill: none; stroke: #898781; stroke-width: 1.5; stroke-dasharray: 5 4; }}
#city th:first-child, #city td:first-child {{ text-align: left; }}
#city th, #city td {{ white-space: nowrap; }}
.table-wrap {{ overflow-x: auto; }}
</style>
<script src="city.js" defer></script>
</head>
<body>
<main>
<h1>Global weather forecast</h1>
<p>Started from the analysis at 00:00 UTC on {start_long}, and run 10 days ahead by a neural
network with 2.4 million parameters on a grid 5.625 degrees wide. It is a learning project,
not an official forecast.</p>
<h2>Your town</h2>
<p>Type a town or city to see the forecast for the nearest of the {cities:,} cities it covers:
every city of at least 500,000 people, every capital, and the biggest town wherever those are
more than 300 km away.</p>
<div class="search">
<label for="place">Town or city</label>
<input id="place" type="search" autocomplete="off" spellcheck="false"
  placeholder="Start typing, like Waterloo" aria-controls="suggestions">
<ul id="suggestions"></ul>
</div>
<div class="units" role="group" aria-label="Units">
<button type="button" data-units="metric" aria-pressed="true">°C, km/h</button>
<button type="button" data-units="us" aria-pressed="false">°F, mph</button>
</div>
<div id="city" aria-live="polite"></div>
<noscript><p>The town search needs JavaScript.</p></noscript>
<p class="small">The network forecasts the average over areas hundreds of kilometres across. To
get closer to the city itself, its temperature is shifted by how much warmer or colder the city
usually is than that area at the same time of year and day, from ERA5 averages for 1990 to 2019
on a 25 km grid. Wind and pressure are for the wider area. The network does not forecast rain,
snow or cloud.</p>
<h2>The whole globe</h2>
<img src="z500.png" alt="Maps of the Z500 forecast 1, 2, 3, 5, 7 and 10 days ahead">
<img src="t2m.png" alt="Maps of the forecast temperature 2 m above the ground 1, 2, 3, 5, 7 and
10 days ahead">
<p>The usual weather is the average over 1979 to 2016. The climate has warmed since then, so
most places come out a little warmer than usual.</p>
<h2>How the recent forecasts did</h2>
<p>Every day, the forecasts from the 10 days before are scored against that day's analysis:
the root mean squared error, weighted by the area of each grid cell, in m²/s² for Z500 and in
kelvin for temperature. The test-year columns are what the same network scored over 2017 and
2018, {source}, for comparison.</p>
{table}
<h2>How it works</h2>
<p>The network learned from 37 years of ERA5, a reconstruction of the global atmosphere. It
predicts how the atmosphere changes over 6 hours and is fed its own output 40 times for a
10-day forecast. The code, the training and every score are in the
<a href="{repo}">repository</a>, with the full write-up in its
<a href="{repo}/blob/main/REPORT.md">report</a>.</p>
<p class="small">Starting data: ECMWF open data, &copy; {year} European Centre for Medium-Range
Weather Forecasts (ECMWF), source www.ecmwf.int, licensed under
<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. It is regridded to 5.625
degrees before the forecast starts. ECMWF does not accept any liability whatsoever for any error
or omission in the data, their availability, or for any loss or damage arising from their use.
The usual weather comes from ERA5, which contains modified Copernicus Climate Change Service
information {year}. Place names come from <a href="https://www.geonames.org/">GeoNames</a>,
licensed under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Made {made}
UTC.</p>
</main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the live forecast and its page.")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--site", type=Path, default=Path("site"))
    parser.add_argument("--web", type=Path, default=Path("web"), help="the page's own files")
    parser.add_argument("--now", help="pretend it is this UTC time, like 2026-12-09T09:00")
    args = parser.parse_args()

    model = load_live(args.models)
    now = np.datetime64(args.now or datetime.now(UTC).replace(tzinfo=None), "m")
    start, index = latest_start(now)
    channels = {channel.name: channel for channel in PRESETS["forecast"]}
    state = analysis(
        start,
        [channels[name] for name in model.config.channels],
        model.latitude,
        model.longitude,
        index=index,
    )
    check_state(model, state)
    steps = forecast(model, state, start, LEAD_DAYS[-1] * STEPS_PER_DAY)
    kept = daily(model, steps)

    archive = args.site / "archive"
    scores_path = args.site / "scores.json"
    scored = [model.config.channels.index(channel) for channel in SCORED.values()]
    new = score_archive(load_archive(archive), start, state[scored], model.latitude)
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else []
    scores = merge_scores(scores, new)
    args.site.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=1) + "\n")
    save_forecast(archive, start, kept)
    prune(archive, start)

    cities = city_forecasts(
        load_cities(args.models),
        model.latitude,
        model.longitude,
        model.config.channels,
        steps,
        start,
        STEP_HOURS,
    )
    (args.site / "cities.json").write_text(
        json.dumps(cities, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    shutil.copyfile(args.models / "places.json", args.site / "places.json")
    shutil.copyfile(args.web / "city.js", args.site / "city.js")

    valid = start + np.timedelta64(24, "h") * np.array(LEAD_DAYS)
    difference = kept - usual(model, valid)
    started = start.astype(object)
    for short, (name, band, title, subtitle, label) in MAPS.items():
        f = list(SCORED).index(short)
        headings = [
            f"Day {days}, {valid[days - 1].astype(object):%a %-d %b}" for days in SHOWN_DAYS
        ]
        figure = live_maps(
            model.longitude,
            model.latitude,
            difference[[days - 1 for days in SHOWN_DAYS], f],
            model.static("land_sea_mask"),
            headings=headings,
            band=band,
            title=f"{title}, forecast from 00 UTC on {started:%-d %B %Y}",
            subtitle=subtitle,
            scale_label=label,
        )
        figure.savefig(args.site / name)

    reference, source = reference_scores(args.results)
    page = PAGE.format(
        start_short=f"{started:%-d %b %Y}",
        start_long=f"{started:%A %-d %B %Y}",
        source=source,
        table=score_table(scores, reference),
        cities=len(cities["cities"]),
        repo=REPO,
        year=started.year,
        made=f"{now.astype(object):%-d %B %Y at %H:%M}",
    )
    (args.site / "index.html").write_text(page)
    (args.site / "forecast.json").write_text(
        json.dumps({"start": str(start), "made": str(now), "scored": len(new)}, indent=1) + "\n"
    )
    print(
        f"forecast from {start} for the globe and {len(cities['cities'])} cities, "
        f"{len(new)} earlier forecasts scored, wrote {args.site}"
    )


if __name__ == "__main__":
    main()
