# Weather Forecaster

A neural network that forecasts global weather up to 10 days ahead, scored on the WeatherBench benchmark.

The full write-up, with the reasoning behind each design choice and every experiment, is in [REPORT.md](REPORT.md).

## How It Works

The model learns from ERA5, a reconstruction of the global atmosphere, on a 64 x 32 grid where each cell is 5.625 degrees wide. It trains on 1979 to 2015, uses 2016 to pick the best weights, and is scored on 2017 and 2018, which it never sees.

The main model, the stepper, predicts how the atmosphere changes over 6 hours. Feeding its output back in gives a forecast for any lead time from one network: 12 steps for 3 days, 40 steps for 10 days. It reads 23 fields, geopotential, temperature, wind and humidity at several heights and the weather at the surface, and is also told the time of day, the season, where the land is and how high the terrain is. It is a residual network with 2.4 million parameters. It trains on single steps first and then on rollouts of up to 8 steps, so that it learns to handle its own mistakes as input.

Scores are root mean squared error, weighted by the area of each grid cell, on the three fields WeatherBench tracks: geopotential at 500 hPa (Z500, the mid-level pressure pattern that steers weather systems), temperature at 850 hPa (T850, about 1.5 km up) and temperature 2 m above the ground (T2M).

## Results

The stepper on the 2017 to 2018 test years. One trained network gives every lead time. Weekly climatology, the strongest forecast that uses no model, is the same at all of them. Lower is better.

| Field | 1 day | 3 days | 5 days | 7 days | 10 days | Weekly climatology |
|---|---|---|---|---|---|---|
| Z500 (m^2/s^2) | 77 | 230 | 435 | 639 | 853 | 795 |
| T850 (K) | 0.69 | 1.27 | 2.05 | 2.83 | 3.65 | 3.26 |
| T2M (K) | 0.75 | 1.19 | 1.69 | 2.21 | 2.79 | 2.91 |

![Forecast error at every lead time for the stepper, persistence, weekly climatology and the CNN](figures/lead_time.png)

It stays ahead of weekly climatology for 9.0 days on Z500, 8.3 days on T850 and all 10 days on T2M.

Next to other models at the two lead times WeatherBench reports:

| Model | Z500 3 days | Z500 5 days | T850 3 days | T850 5 days |
|---|---|---|---|---|
| Stepper | 230 | 435 | 1.27 | 2.05 |
| The WeatherBench paper's CNN, rebuilt here | 623 | 740 | 2.67 | 3.12 |
| Rasp and Thuerey 2021, the best learned model on the WeatherBench leaderboard | 268 | 499 | 1.65 | 2.41 |
| IFS T63, a physical model on a grid about 1.9 degrees wide | 268 | 463 | 1.85 | 2.52 |
| Operational IFS, the European weather centre's full forecast | 154 | 334 | 1.36 | 2.03 |

The last three rows are published scores on the original WeatherBench files, a different version of the same data on which every score comes out a few percent higher. Allowing for that, the stepper beats every learned model on the leaderboard, and beats IFS T63 everywhere except Z500 at 5 days, which is too close to call. The operational IFS is still well ahead on Z500.

Rollout training matters most at long lead times. Against the same network trained on single steps only, with the same compute, its error is 3 to 10 percent higher at 6 hours but 9 to 13 percent lower at 3 and 5 days.

![Maps of Z500 one, three and five days after 17 March 2017, with what happened above and the stepper's forecast below](figures/forecast_z500.png)

A typical forecast next to what really happened, picked as the one with the median 5-day error among 242 forecasts through the test years. The maps show where the highs and lows are. After 5 days the large features are still in the right places, but their strength and exact position have drifted.

The stepper trained in 2 hours 34 minutes on a free Kaggle T4 GPU.

## Live Forecast

The stepper also forecasts the real weather every day. A GitHub Actions job takes the latest 00 UTC analysis from the European weather centre's free open data, regrids it to the model's grid, runs the stepper 10 days ahead and publishes maps at [kairavt.github.io/weather-forecaster](https://kairavt.github.io/weather-forecaster/). Each day it also scores the forecasts from the 10 days before against that day's analysis, so the page keeps a record of how good the live forecasts really are.

The model learned from ERA5, so the live data has to look like it. The regridding averages each coarse cell over the fine grid, the way WeatherBench 2 made the training data, and on a time step of ERA5 it reproduces their 64 x 32 copy to within 1.5 parts in 100,000 on every field.

The weather centre's analysis is not the same as ERA5, which the model trained on. Started from it at 00 UTC on every day of 2017 and 2018 and scored against ERA5, the stepper's error is 1 to 6 percent higher at 1 day than when started from ERA5, and under 1 percent higher from 3 days on, so the live forecast should be about as good as the test years.

Visitors can also type their town. The page gives the forecast for the nearest of 1,648 cities: every city of at least 500,000 people, every capital, and the biggest town wherever those are more than 300 km away. So every one of the 34,250 places in the GeoNames list is within 300 km of a forecast city, and half are within 59 km. It shows the next 2 days in the model's own 6-hour steps, then all 10 days as a chart and a table of each day. A grid cell is hundreds of kilometres across, so each city's temperature is shifted by how much warmer or colder the city usually is than the model's grid there, measured on ERA5's 25 km grid for each week of the year and time of day. The shift averages 1.7 K and is more than 3 K over the year for 13 percent of the cities. Bogotá, for example, is usually 10 K colder than the grid there, which averages it with the lowlands around it.

## Limitations

- The models are trained and scored on the WeatherBench 2 copy of the data, so comparisons with published models carry a gap of a few percent between the two data versions, which the report measures.
- The grid is coarse. One cell is about 600 km wide at the equator, so the model cannot see storms, fronts or anything local.
- The stepper gives a single forecast with no measure of how sure it is, and its scores come from one training run with one random seed.
- The live forecast is scored against the European weather centre's analysis rather than ERA5, so its scores are close to the test-year ones but not the same measure.
- The town forecasts are not checked against weather measured in the towns. The temperature shift corrects how a city usually differs from its area, not how a given day's weather does, and wind and pressure are for the whole area.
- GitHub pauses scheduled jobs in a public repository after 60 days without activity. The live forecast then stops until the job is turned back on in the Actions tab.

## Files

- `src/weather_forecaster/era5.py` downloads ERA5 channels from the public WeatherBench 2 bucket and reads them back as memory-mapped arrays
- `src/weather_forecaster/weatherbench1.py` downloads the original WeatherBench files and converts them to the same layout
- `src/weather_forecaster/metrics.py` latitude-weighted RMSE and anomaly correlation
- `src/weather_forecaster/baselines.py` persistence and climatology forecasts
- `src/weather_forecaster/dataset.py` stacks channels and normalizes them for training
- `src/weather_forecaster/models.py` the CNN and the residual network
- `src/weather_forecaster/train.py` training loop and scoring for the CNN
- `src/weather_forecaster/features.py` the stepper's extra inputs: time of day, season, land and terrain
- `src/weather_forecaster/stepper.py` the 6-hour step, rollouts and scoring at every lead time
- `src/weather_forecaster/train_stepper.py` rollout training for the stepper
- `src/weather_forecaster/forecast.py` runs single forecasts from a trained stepper
- `src/weather_forecaster/plots.py` the charts and maps
- `src/weather_forecaster/regrid.py` conservative regridding from a fine grid to the model's grid, and reading a grid at scattered places
- `src/weather_forecaster/opendata.py` downloads the latest analysis from the European weather centre's open data
- `src/weather_forecaster/live.py` runs the live forecast and keeps score of it
- `src/weather_forecaster/cities.py` picks the forecast cities and makes their forecasts
- `web/city.js` the town search on the live forecast's page
- `scripts/` command-line entry points for downloading, baselines, training, charts and the live forecast
- `notebooks/colab_train.ipynb` trains the CNN on a free Google Colab GPU
- `notebooks/kaggle_train.ipynb` trains the stepper on a free Kaggle GPU
- `models/` the trained stepper, the fixed maps it reads and the usual weather for each week, and the forecast cities, the places people look them up by and each city's usual temperature, for the live forecast
- `.github/workflows/live.yml` runs the live forecast every day and publishes it to the `gh-pages` branch
- `tests/` unit tests for the downloader, metrics, baselines, normalization, models, stepper, both training loops, single forecasts, the charts, the original data, the regridding, the open data, the live forecast and the city forecasts
- `results/` scores written by the scripts, with those on the original data in `results/weatherbench1/` and the checks for the live forecast in `results/live/`
- `figures/` charts and maps drawn from the scores and the trained stepper
- `REPORT.md` the full write-up

## Tech Stack

- Python, PyTorch
- NumPy, Zarr, gcsfs, h5py
- Matplotlib
- ecCodes for the GRIB files of the live data
- Plain JavaScript for the town search, with no libraries
- GeoNames for place names
- GitHub Actions and GitHub Pages
- pytest, ruff

## How to Run

```
python3 -m venv venv
source venv/bin/activate
pip install -e . pytest

python scripts/download.py --preset baselines   # about 1.5 GB into data/
python scripts/baselines.py
python scripts/train.py --lead-days 3
pytest
```

Training saves its progress after every epoch, so running the same command again continues an interrupted run from the last completed epoch.

To train on a free GPU instead of your own machine, open `notebooks/colab_train.ipynb` in Google Colab and choose Runtime > Run all.

The stepper needs more data and hours of GPU time:

```
python scripts/download.py --preset forecast --out data/era5_forecast   # about 12 GB
python scripts/train_stepper.py
```

To train it on a free Kaggle GPU, import `notebooks/kaggle_train.ipynb` into Kaggle, set the accelerator to GPU T4 x2, turn the internet on, and choose Save Version > Save & Run All. The run continues with the tab closed. Setting `MODE` in its first cell to `"no-rollout"` trains the comparison without rollouts, which on your own machine is:

```
python scripts/train_stepper.py --phases 1:32 --name stepper-no-rollout
```

To score the baselines on the original WeatherBench files and compare the two data versions (about 5.7 GB downloaded, 1.4 GB kept):

```
python scripts/download_weatherbench1.py
python scripts/baselines.py --data data/weatherbench1 --out results/weatherbench1
python scripts/compare_data_versions.py
```

To redraw the charts from the scores in `results/`:

```
python scripts/plot_results.py
```

The forecast maps need the trained stepper and the test years of its 23 fields, about 0.5 GB:

```
python scripts/download.py --preset forecast --start 2017-01-01T00 --end 2018-12-31T18 --out data/era5_forecast_test
python scripts/plot_forecast.py --model runs/stepper/model.pt
```

To check the regridding against the WeatherBench 2 copy of ERA5 (about 220 MB downloaded):

```
python scripts/check_regridding.py
```

To measure what starting from the operational analysis instead of ERA5 costs (0.5 GB downloaded, about 5 minutes on a laptop GPU, needs the trained stepper and the test years of its 23 fields):

```
python scripts/download.py --preset forecast --start 2017-01-01T00 --end 2018-12-31T18 --out data/hres_t0_test --no-static --allow-missing --url gs://weatherbench2/datasets/hres_t0/2016-2022-6h-64x32_equiangular_conservative.zarr
python scripts/score_operational_start.py --model runs/stepper/model.pt
```

To make today's live forecast and its page in `site/` (about 15 MB downloaded, under a minute on a CPU):

```
python scripts/live_forecast.py --site site
```

To pick the forecast cities again and measure their usual temperatures (3.5 MB downloaded from GeoNames and up to 2.6 GB of ERA5 averages read, with only a few MB kept):

```
python scripts/make_cities.py
python scripts/city_climate.py
```
