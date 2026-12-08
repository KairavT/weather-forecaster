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

## Limitations

- The models are trained and scored on the WeatherBench 2 copy of the data, so comparisons with published models carry a gap of a few percent between the two data versions, which the report measures.
- The grid is coarse. One cell is about 600 km wide at the equator, so the model cannot see storms, fronts or anything local.
- The stepper gives a single forecast with no measure of how sure it is, and its scores come from one training run with one random seed.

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
- `scripts/` command-line entry points for downloading, baselines, training and charts
- `notebooks/colab_train.ipynb` trains the CNN on a free Google Colab GPU
- `notebooks/kaggle_train.ipynb` trains the stepper on a free Kaggle GPU
- `tests/` unit tests for the downloader, metrics, baselines, normalization, models, stepper, both training loops, single forecasts, the charts and the original data
- `results/` scores written by the scripts, with those on the original data in `results/weatherbench1/`
- `figures/` charts and maps drawn from the scores and the trained stepper
- `REPORT.md` the full write-up

## Tech Stack

- Python, PyTorch
- NumPy, Zarr, gcsfs, h5py
- Matplotlib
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
