# Weather Forecaster Report

This is the full write-up of the project: what was built, why each part is the way it is, and what the results show. The README has the short version.

## The Task

A weather forecast starts from the best estimate of the atmosphere now and predicts how it will change. Weather centres do this by solving the equations of fluid motion on supercomputers. Since 2023, networks trained on past weather have beaten the best of those models on most scores, but they run on grids 0.25 degrees wide and train for weeks on many accelerators: GraphCast trained for about four weeks on 32 TPUs (Lam et al. 2023). This project asks how good a forecast can get on one free GPU, which means a much coarser grid.

WeatherBench (Rasp et al. 2020) is the benchmark built for that question. It fixes the data, the split and the scores so that results from different papers can be compared:

- Train on 1979 to 2015. 2016 can be used to choose settings and to decide when to stop training.
- Score on 2017 and 2018, which no model sees during training.
- Report the error on geopotential at 500 hPa (Z500) and temperature at 850 hPa (T850) 3 and 5 days ahead. Temperature 2 m above the ground (T2M) is reported as well.

Z500 is the height of the surface where the pressure is 500 hPa, about 5.5 km up. Its ridges and troughs are the large highs and lows that steer weather systems, so it is the standard first test of a forecast. T850 is the temperature about 1.5 km up, above the daily heating and cooling of the ground. T2M is the temperature people feel.

The score is root mean squared error. Grid cells near the poles cover less area than cells near the equator, so each squared error is weighted by the cosine of its latitude, with the weights scaled to average 1. The weighted squared errors are averaged over the grid and over every forecast in the test years, and the root is taken last. This is what the WeatherBench scoring code computes. The paper prints a slightly different formula, the average of each forecast's own RMSE, which never comes out higher. `metrics.py` has both, and every score here uses the first.

A score only means something next to forecasts that need no model. WeatherBench uses three:

- Persistence: the weather stays exactly as it is now.
- Climatology: the weather will be the long-term average for that place, here the mean over 1979 to 2016.
- Weekly climatology: the long-term average for that place and that week of the year.

Persistence is good for the first hours and gets worse the further ahead it looks. Weekly climatology knows the seasons, and its error does not grow with lead time, so it is the one to beat at long range. On Z500, persistence falls behind it after 1.9 days.

## Data

ERA5 (Hersbach et al. 2020) is the European weather centre's reanalysis: a reconstruction of the global atmosphere every hour since 1940, made by combining past observations with a weather model. It is the usual training data for learned forecasters. This project uses the copy that WeatherBench 2 (Rasp et al. 2024) keeps in a public Google Cloud bucket, sampled every 6 hours from 1959 to 2023 and averaged onto a grid of 64 longitudes by 32 latitudes, 5.625 degrees apart. The rows run from 87.2 degrees south to 87.2 degrees north, so none sits on a pole.

`era5.py` reads the bucket anonymously with Zarr and downloads only the fields and years asked for. One field at one pressure level is a channel, saved as its own float32 array with shape (time, latitude, longitude). The training code memory-maps these files, so it can read any time step without loading a whole file. The three scored fields for 1979 to 2018 take 1.5 GB, and the stepper's 23 fields with two fixed maps take about 12 GB.

The training years, 1979 to 2015, hold 54,056 states 6 hours apart, and the test years hold 2,920. Each channel is standardized with the mean and standard deviation of the training years only, so nothing about the test years leaks into the inputs.

The original WeatherBench files are a different version of the same data. They are hourly, and each coarse cell was interpolated between the nearest points of the fine grid, while the WeatherBench 2 copy averages each coarse cell over all the fine points inside it. The grids are identical but the values are not. `weatherbench1.py` downloads the original files from the Technical University of Munich's server and converts them to the same layout, so the same scoring code runs on both.

## Baselines

The baselines on the test years, scored twice with the same code: on the WeatherBench 2 data the models here use, and on the original files the paper used. Next to them are the numbers published in the WeatherBench paper (Rasp et al. 2020, Table 2). Lower is better.

| Field | Baseline | WeatherBench 2 data | Original data | Published |
|---|---|---|---|---|
| Z500 (m^2/s^2) | persistence 3d | 906 | 936 | 936 |
| Z500 (m^2/s^2) | persistence 5d | 1003 | 1033 | 1033 |
| Z500 (m^2/s^2) | climatology | 1058 | 1075 | 1075 |
| Z500 (m^2/s^2) | weekly climatology | 795 | 816 | 816 |
| T850 (K) | persistence 3d | 3.92 | 4.29 | 4.23 |
| T850 (K) | persistence 5d | 4.20 | 4.56 | 4.56 |
| T850 (K) | climatology | 5.35 | 5.51 | 5.51 |
| T850 (K) | weekly climatology | 3.26 | 3.50 | 3.50 |
| T2M (K) | persistence 3d | 2.60 | 3.00 | 3.00 |
| T2M (K) | persistence 5d | 2.88 | 3.27 | 3.27 |
| T2M (K) | climatology | 5.89 | 6.07 | 6.07 |
| T2M (K) | weekly climatology | 2.91 | 3.19 | 3.19 |

On the WeatherBench 2 data every baseline comes out lower than published, by 1.6 to 3.2 percent for Z500 and by 3 to 13 percent for temperature. On the original files the same code reproduces the published numbers: 11 of the 12 match to every digit the paper gives. That confirms the scoring code and pins the gap on the data version.

The twelfth, T850 persistence at 3 days, comes out at 4.29 against a published 4.23. Sampling the test years every hour instead of every 6 hours does not change that, and neither does the paper's other formula for the error. It may be a typo in the paper, but that is a guess.

Why does the version matter? `compare_data_versions.py` splits every latitude row into waves around the globe with a Fourier transform and compares how much variance each version has at each wavenumber over the test years, weighted by latitude. At the largest scales, waves that go round the globe 1 to 4 times, the original data has only 4 to 8 percent more variance. At the smallest, 16 to 32 times round, it has 1.8 times as much on Z500, 2.8 times on T850 and 3.3 times on T2M. Averaging over a cell smooths away small-scale detail that interpolation keeps, and small-scale detail is the hardest part to forecast. So every forecast scores worse on the original data, and the field with the most extra detail, T2M, has the largest gaps.

The two versions of Z500 also differ from each other by 48 m^2/s^2 RMS, more than the stepper's 6-hour forecast error of 36. Scores on the two versions cannot be compared closely, least of all at short lead times. Where this report compares the models here with published ones, it allows for the gap the forecast-like baselines show: persistence and weekly climatology score about 3 percent lower on Z500 and 7 to 8 percent lower on T850 on the WeatherBench 2 data.
