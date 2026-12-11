# Weather Forecaster Report

This is the full write-up of the project: what was built, why each part is the way it is, and what the results show. The README has the short version.

## Summary

A residual network with 2.4 million parameters learns to move the global atmosphere forward 6 hours at a time, from 37 years of ERA5 data on a 5.625 degree grid. It trained in 2 hours 34 minutes on one free Kaggle GPU, and the one trained network forecasts every lead time out to 10 days.

On the WeatherBench test years, 2017 and 2018, its error on Z500 is 230 m^2/s^2 at 3 days and 435 at 5 days, 63 and 43 percent lower than the CNN in the WeatherBench paper. It stays ahead of weekly climatology, the strongest forecast that uses no model, for 9.0 days on Z500, 8.3 days on T850 and all 10 days on T2M.

Against published scores on the same benchmark, its 3-day and 5-day errors are lower than those of every learned model on the original WeatherBench leaderboard, by 13 to 23 percent against the best of them. It is also ahead of IFS T63, a physical weather model on a grid about three times finer, everywhere except Z500 at 5 days, which is too close to call. The full-resolution forecast of the European weather centre is still well ahead on Z500.

Two side studies back these numbers up. Training the same network without rollouts, with the compute matched, shows what rollout training adds: with rollouts the error is 3 to 10 percent higher at 6 hours but 9 to 13 percent lower at 3 and 5 days. And scoring the baselines on the original WeatherBench files reproduces 11 of the paper's 12 published baseline numbers exactly, which explains why scores on the newer copy of the data used here come out lower than published.

The same network also runs as a live daily forecast. It starts from the European weather centre's free open data, regridded exactly the way the training data was made, and its maps are published every day with GitHub Pages and scored as the days they forecast arrive. Started from that analysis instead of ERA5, its error over the test years is 1 to 6 percent higher at 1 day and under 1 percent higher from 3 days on. Visitors can look up their town and get the forecast for the nearest of 1,648 cities, with each city's temperature shifted by how much warmer or colder it usually is than the model's coarse grid there.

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

## First Model: The WeatherBench CNN

Before building anything new, the project rebuilds the simplest network in the WeatherBench paper and checks that it scores what the paper says. If it did not, something in the data, the training or the scoring would be wrong, and every later number would be in doubt.

The network is five convolutions with 5 x 5 kernels, 64 channels wide, with ELU activations between them, 313,858 parameters in all. It reads Z500 and T850 at one time and predicts both fields at one fixed lead time, so the 3-day and 5-day forecasts are two separately trained networks. Longitude wraps around the globe, so each convolution pads the east edge of the map with the west edge and the west edge with the east (`GlobeConv` in `models.py`). Nothing lies beyond the poles, so the latitude direction is padded with zeros.

Training minimizes the latitude-weighted squared error of the standardized fields, using AdamW with a learning rate of 5e-4 on a cosine schedule and batches of 128. Each network trained for 30 epochs on a free Colab T4 GPU, about 37 minutes per network, and kept the weights that scored best on 2016.

| Field | Lead time | This repo | Published CNN | Weekly climatology |
|---|---|---|---|---|
| Z500 (m^2/s^2) | 3 days | 623 | 626 | 795 |
| Z500 (m^2/s^2) | 5 days | 740 | 757 | 795 |
| T850 (K) | 3 days | 2.67 | 2.87 | 3.26 |
| T850 (K) | 5 days | 3.12 | 3.37 | 3.26 |

The network beats every no-model baseline at both lead times and lands within a few percent of the published CNN. That is a match, not an improvement: the baselines on this data version already score 2 to 8 percent lower than published, and the gaps here are no larger. So the pipeline works.

Its Z500 error is 22 percent lower than weekly climatology's at 3 days but only 7 percent lower at 5 days. The atmosphere is chaotic: small errors in the starting state grow until a forecast is no better than the usual weather for the time of year. Every forecast runs into that limit sooner or later, and the question is how late.

## Second Model: The Stepper

The CNN has two weaknesses. Each lead time needs its own network, and each network sees only two fields at one moment, which says little about where the weather is heading. The stepper addresses both.

### One Step at a Time

The stepper predicts how the atmosphere changes over 6 hours. Feeding its output back in as the next input gives a forecast for any lead time from one network: 12 steps for 3 days, 40 steps for 10 days. Physical models work this way, and so do the large learned forecasters such as GraphCast.

One 6-hour step is a mostly local problem. Weather systems drift a few hundred kilometres in 6 hours, less than one grid cell, and even the fastest air in the jet stream covers only a few cells. A convolutional network, which combines each cell with its neighbours, suits that. The stepper's 18 stacked 3 x 3 convolutions let each cell draw on 18 cells in every direction, more than one step needs, and over a long forecast information travels further by passing through many steps.

### Predicting the Change

The network outputs the change over the step, which is added to the current state (`Stepper` in `stepper.py`). Most of the next state is the current state, so predicting only the change spares the network from copying 23 fields through all its layers.

The change is measured in units of each channel's typical step: the standard deviation of its 6-hour change over the training years. Standardized fields alone would not be enough. Z500 varies a lot across the globe and the year but moves little in 6 hours, about 7 percent of its spread, while the wind 10 m above the ground changes by about 30 percent of its spread. A loss on standardized fields would barely notice errors in the slow channels. In units of a typical step every channel is an equally hard target, and the loss weighs them evenly.

The last layer starts at zero, so before any training the network predicts no change at all, which is the persistence forecast. Training starts from a sensible forecast instead of from noise.

### Inputs

The stepper reads 23 fields and predicts the same 23:

- geopotential, temperature and both wind components at 250, 500, 700 and 850 hPa, which together describe the large-scale flow from near the ground up to the jet stream
- specific humidity at 500, 700 and 850 hPa, where most of the water vapour is
- temperature and both wind components near the ground, and the pressure at sea level

It is also told things that cannot be read off the weather itself (`features.py`). All of them are known in advance for any future time, which is what lets a forecast keep stepping:

- the local time of day, as the sine and cosine of the sun's position at each longitude, because the ground heats by day and cools at night
- the season, as the sine and cosine of the time of year
- the sine and cosine of latitude, which tell the hemispheres apart, so that a date can mean winter in one and summer in the other
- where the land is and how high the ground is

That makes 31 input channels.

### The Network

The network is a stack of residual blocks at one width (`ResNet` in `models.py`). A 3 x 3 convolution lifts the 31 inputs to 128 channels. Each of the 8 blocks applies normalization, a SiLU activation and a convolution twice, and adds the result to its input, so each block learns a correction. A last normalization, activation and convolution map the 128 channels to the 23 changes. Every convolution wraps around in longitude like the CNN's. In all the network has 2,428,055 parameters.

The normalization is group normalization, which normalizes each example on its own. Batch normalization uses statistics of the whole batch, which would be noisy with the 8 starting states of the longest rollouts and are swapped for running averages when forecasting. Group normalization does the same thing in training and in forecasting, at any batch size.

### Rollout Training

A network trained only to get the next 6 hours right has never seen its own mistakes as input. In a forecast, every input after the first is its own slightly wrong output, and the errors compound. Rollout training addresses this (`train_stepper.py`). The network runs forward several steps from a true state, every step is compared with what really happened, and the error at the last step is passed back through all the steps before it. The network learns to make steps that stay sensible when they are fed back in.

A rollout through a network that cannot yet make one good step teaches little and costs several times as much, so training follows a curriculum: 16 epochs on single steps, then 6 epochs on rollouts of 2 steps, 6 on 4 steps and 4 on 8 steps, which is 2 days. GraphCast trains in a similar way, finishing on rollouts of up to 12 steps (Lam et al. 2023).

Every update runs 64 network steps, whatever the rollout length: 64 starting states for single steps, 32 for rollouts of 2, down to 8 for rollouts of 8. So every update costs about the same time and memory, and every epoch has the same 844 updates. An epoch of 8-step rollouts starts from only an eighth of the training states, but runs as many network steps. This also lets the comparison without rollouts below run exactly the same compute.

The loss is the latitude-weighted squared error in units of a typical step, averaged over the 23 channels and over every step of the rollout.

### Optimization

AdamW, with the learning rate rising over the first 500 updates to 1e-3 and then falling along a cosine to 3e-5 at the end of the 32 epochs, 27,008 updates in all. Gradients are clipped to a norm of 1. On the GPU the network runs in half precision, which is faster, with the loss scaled up so that small gradients do not round to zero. Adding the change to the state stays in full precision, so that small changes are not rounded away over 40 steps.

After every epoch the model forecasts 3 days ahead from every other 6-hour step of 2016 and is scored on all 23 channels, each in units of its own spread. The weights from the best epoch are kept. For both runs here that was the last epoch, so the validation score was still improving when training ended.

The run took 2 hours 34 minutes on a free Kaggle T4 GPU and used at most 2.98 GB of its memory.

## Results

The stepper on the test years. One trained network gives every lead time, and weekly climatology is the same at all of them.

| Field | 1 day | 3 days | 5 days | 7 days | 10 days | Weekly climatology |
|---|---|---|---|---|---|---|
| Z500 (m^2/s^2) | 77 | 230 | 435 | 639 | 853 | 795 |
| T850 (K) | 0.69 | 1.27 | 2.05 | 2.83 | 3.65 | 3.26 |
| T2M (K) | 0.75 | 1.19 | 1.69 | 2.21 | 2.79 | 2.91 |

The stepper cuts the first network's Z500 error by 63 percent at 3 days and 41 percent at 5 days, and its T850 error by 52 and 34 percent. It stays ahead of weekly climatology for more than 8 days on Z500 and T850, and for all 10 days on T2M.

![Forecast error at every lead time for the stepper, persistence, weekly climatology and the CNN](figures/lead_time.png)

The same scores at every lead time. Each curve starts at zero because a forecast starts from the true state. The dots mark where the stepper's error reaches weekly climatology: day 9.0 on Z500 and day 8.3 on T850. Persistence zigzags on temperature because a forecast 12 hours ahead compares day with night.

![Maps of Z500 one, three and five days after 17 March 2017, with what happened above and the stepper's forecast below](figures/forecast_z500.png)

One forecast next to what really happened. The maps show how far Z500 is from its usual pattern for the week of the year, which is where the highs and lows are. The start date was not chosen by eye. Forecasts were started every 3 days through 2017 and 2018, 242 in all, and this is the one with the median 5-day error, so it is a typical forecast. After 1 day the forecast is hard to tell from the truth. After 5 days the large features are still in the right places, but their strength and exact position have drifted.

### Against Published Models

The WeatherBench paper and its leaderboard score physical models and other learned models by the same rules. IFS is the model of the European weather centre: operational IFS is its full-resolution forecast, and T63 and T42 are the same model run on coarse grids.

| Model | Kind | Z500 3 days | Z500 5 days | T850 3 days | T850 5 days |
|---|---|---|---|---|---|
| Operational IFS | physical, 10 km grid | 154 | 334 | 1.36 | 2.03 |
| Stepper (this repo) | learned, 5.625 degrees | 230 | 435 | 1.27 | 2.05 |
| IFS T63 | physical, about 1.9 degrees | 268 | 463 | 1.85 | 2.52 |
| Rasp and Thuerey 2021 | learned, 5.625 degrees | 268 | 499 | 1.65 | 2.41 |
| Weyn et al. 2020 | learned, 2 degrees | 373 | 611 | 1.98 | 2.87 |
| Clare et al. 2021 | learned, 5.625 degrees | 375 | 627 | 2.11 | 2.91 |
| IFS T42 | physical, about 2.8 degrees | 489 | 743 | 3.09 | 3.83 |
| WeatherBench CNN | learned, 5.625 degrees | 626 | 757 | 2.87 | 3.37 |

Every row but the stepper is a published score on the original WeatherBench data, so small gaps mean nothing: on the WeatherBench 2 data the baselines score about 3 percent lower on Z500 and 7 to 8 percent lower on T850. Allowing for that:

- The stepper is ahead of every learned model on the leaderboard. The best of them is a ResNet that Rasp and Thuerey pretrained on climate model simulations before training on ERA5. Against it the stepper's error is 14 and 13 percent lower on Z500 at 3 and 5 days, and 23 and 15 percent lower on T850, all beyond the margin.
- It is clearly ahead of IFS T42 everywhere, and ahead of IFS T63 on T850 and on Z500 at 3 days, where its error is 14 percent lower. At 5 days its Z500 error is 6 percent lower than IFS T63's, too close to the margin to call.
- The operational IFS is well ahead on Z500. On T850 the two look level, but the difference is inside the margin, so the stepper is likely still behind.

Two things keep this in proportion. The leaderboard has not been updated since November 2021. The learned forecasters that came later, such as Pangu-Weather (Bi et al. 2023) and GraphCast (Lam et al. 2023), beat the operational IFS on most scores on a 0.25 degree grid, and they are scored on WeatherBench 2 instead. And several things differ between the stepper and the older learned models, such as which fields go in, whether the model steps or jumps straight to the lead time, and what extra inputs it gets. This repo measures only one of them, rollout training, in the next section.

## What Rollout Training Adds

To measure what rollout training adds, the same network was trained a second time on single steps only (`--phases 1:32`). Both runs start from the same weights and use the same data and settings for 32 epochs, with the same 844 updates per epoch and the same 64 network steps per update. Apart from the rollouts, only the order of the examples differs.

| Field | Training | 6 hours | 1 day | 3 days | 5 days | 10 days |
|---|---|---|---|---|---|---|
| Z500 (m^2/s^2) | with rollouts | 36 | 77 | 230 | 435 | 853 |
| Z500 (m^2/s^2) | single steps only | 33 | 81 | 260 | 493 | 930 |
| T850 (K) | with rollouts | 0.40 | 0.69 | 1.27 | 2.05 | 3.65 |
| T850 (K) | single steps only | 0.38 | 0.70 | 1.42 | 2.30 | 3.89 |
| T2M (K) | with rollouts | 0.51 | 0.75 | 1.19 | 1.69 | 2.79 |
| T2M (K) | single steps only | 0.47 | 0.78 | 1.33 | 1.93 | 3.06 |

![How much lower the error is with rollout training than without, at every lead time, for Z500, T850 and T2M](figures/rollout_gain.png)

Rollouts trade a little accuracy on the first step for a lot later on. At 6 hours the rollout network's error is 3 to 10 percent higher on all 23 fields: the single-step network is better at the one thing it was trained for. From 1 day on the rollout network's error is lower on all 23, by 9 to 13 percent at 3 and 5 days and still by 5 to 12 percent at 10 days. That moves the point where the error reaches weekly climatology from day 7.9 to day 9.0 on Z500 and from day 7.4 to day 8.3 on T850. On T2M the single-step network reaches it at day 9.0, while the rollout network stays ahead for all 10 days.

![Z500 error 3 days ahead on the 2016 validation year after every epoch, for the runs with and without rollouts](figures/training_history.png)

The validation scores during training show when the gain appears. For the first 16 epochs the two runs train the same way and differ only in the order of the examples, yet their 3-day Z500 errors differ by up to 13 percent from epoch to epoch, so one epoch's score says little. Over the 2-step phase the rollout run pulls ahead and then falls level again. From epoch 24, the second epoch of 4-step rollouts, it is ahead after every epoch, and the gap is widest at the end, 230 against 264.

Over the 16 rollout epochs the rollout run's error fell from about 310 to 230. The single-step run kept improving over the same epochs too, to 264, so a little under half of that fall comes from the rollouts and the rest from training longer.

The run without rollouts took 2 hours 46 minutes, against 2 hours 34 minutes with them.

## Live Forecast

The stepper also runs as a live forecast. Every morning a GitHub Actions job makes a 10-day forecast from that day's 00 UTC analysis and publishes it at [kairavt.github.io/weather-forecaster](https://kairavt.github.io/weather-forecaster/) (`live.py` and `scripts/live_forecast.py`).

### Starting Data

ERA5 comes out about five days late, too late to start a forecast from. The European weather centre publishes its operational forecasts as open data under a CC BY 4.0 licence, on a 0.25 degree grid, a few hours after they start. Step 0 of each forecast is the analysis it starts from, and it has all 23 fields the stepper reads. Each file comes with an index of where every field sits in it, so `opendata.py` downloads only those 23 fields with HTTP range requests, about 15 MB, and decodes them with ecCodes.

### Regridding

The fields then go from 721 x 1440 points to the model's 32 x 64 cells. `regrid.py` does this conservatively: each coarse cell becomes the area-weighted average of the fine cells it overlaps, with every fine cell counted by the share of its area inside, and with areas measured by the sine of latitude. Latitude and longitude are handled one after the other as two small matrix products, and longitude wraps around the globe.

This has to match how the training data was made, or the model would start from data unlike anything it learned from. WeatherBench 2 keeps ERA5 on the 0.25 degree grid as well, so `check_regridding.py` regrids one time step of it and compares the result with the 64 x 32 copy the stepper trained on. On all 23 fields and both fixed maps, the RMS difference is at most 1.5 parts in 100,000 of the field's spread, and a few parts in a million for most. That is the rounding of 32-bit numbers, so the method is the same.

Before forecasting, `check_state` compares every field with the training data and refuses one that looks wrong, such as geopotential height in metres where geopotential is expected. A mistake like that would still produce a forecast, just a wrong one.

### Starting From the Operational Analysis

The analysis is not ERA5. It comes from a newer and finer version of the centre's model, with different observations, so even after the same regridding the two disagree. Over the test years their Z500 differs by 24 m^2/s^2 RMS, about two thirds of the stepper's 6-hour forecast error. The stepper never saw a starting state like that in training.

WeatherBench 2 keeps the operational analyses for 2016 to 2022 on the same 64 x 32 grid, so `score_operational_start.py` measures what this costs. Like the live forecast, it starts the stepper at 00 UTC on every day of 2017 and 2018, once from the operational analysis and once from ERA5, and scores both against ERA5. The analysis is missing geopotential at 850 hPa at 75 time steps, which are skipped, so 708 forecasts remain.

| Field | Started from | 1 day | 3 days | 5 days | 10 days |
|---|---|---|---|---|---|
| Z500 (m^2/s^2) | ERA5 | 76 | 229 | 434 | 853 |
| Z500 (m^2/s^2) | operational analysis | 79 | 231 | 436 | 851 |
| T850 (K) | ERA5 | 0.69 | 1.27 | 2.05 | 3.65 |
| T850 (K) | operational analysis | 0.72 | 1.28 | 2.06 | 3.65 |
| T2M (K) | ERA5 | 0.76 | 1.19 | 1.68 | 2.77 |
| T2M (K) | operational analysis | 0.80 | 1.19 | 1.68 | 2.77 |

The cost fades fast. Started from the operational analysis, the error is 1 to 6 percent higher at 1 day across the 23 fields, and under 1 percent on every field from 3 days on. The gap between the two starting states is small next to the errors the forecast builds up by itself, so the live forecast should score about as well as the test years. Part of the early gap is not the forecast's doing at all: the scores are against ERA5, which the operational analysis never matched exactly.

### Keeping Score

The page shows maps of Z500 and T2M 1, 2, 3, 5, 7 and 10 days ahead, as differences from the usual weather at 00 UTC for that week of the year, averaged over 1979 to 2016. Each run keeps the daily fields of its forecast for 10 days. When a new analysis comes in, every kept forecast that reaches that day is scored against it, and the scores build up in a file on the site. The site lives on a branch of its own, which is replaced by a single commit every day so that it never grows.

The whole run takes about 20 seconds on a laptop CPU, most of it downloading.

### Forecasts for Towns

The page also has a search: a visitor types their town and gets the forecast for the nearest city that has one (`cities.py`, `scripts/make_cities.py` and `web/city.js`). The towns come from GeoNames, every place with more than 15,000 people, 34,250 in all. The forecast cities are every city of at least 500,000 people and every capital, 1,281 of them. Then, going from the biggest town down, any town more than 300 km from all the cities picked so far is added, 367 regional centres such as Halifax, Minneapolis and Honolulu. Without them Honolulu's nearest forecast city would be Majuro, 3,700 km away. Now no town is more than 300 km from its forecast city, half are within 59 km, and 74 percent of the people in the list live within 50 km of one. Each town's forecast city is worked out in advance, so the search runs in the visitor's browser from a list of 1.5 MB and nothing they type is sent anywhere.

The stepper's grid is too coarse for a town as it is. Read between the four nearest grid points, the temperature at a city is that of an area hundreds of kilometres across, and a city can be usually much warmer or colder than its area: higher up, on a coast, in a valley. So each city's temperature is shifted by its usual difference from its area, a standard way to bring a coarse forecast down to one place. `scripts/city_climate.py` reads WeatherBench 2's ERA5 averages for 1990 to 2019 on the 0.25 degree grid, at 00, 06, 12 and 18 UTC on the middle day of each week of the year. For every city it keeps that average read at the city, and the same field regridded to the stepper's grid the way the training data was made, then read at the city. The temperature at a city is the stepper's temperature there plus the difference between the two, for that week and time of day.

The difference averages 1.7 K, about twice the stepper's own T2M error at 1 day, and is more than 3 K over the year for 13 percent of the cities. It is largest around mountains. Bogotá, Quito and La Paz are usually 9 to 10 K colder than the stepper's grid there, which averages them with the lowlands around them. Peshawar, at the foot of the Hindu Kush, is 11 K warmer, because its grid area takes in the mountains.

Wind and sea-level pressure are read from the grid as they are, as the weather of the wider area, and the stepper does not forecast rain, snow or cloud. Each day's run writes the 40 forecast steps of every city to a file of 1.6 MB, about 400 KB compressed, which the page loads only once a town is picked. It shows a table of the next 2 days in 6-hour steps, counted from when the visitor looks, then a chart of the temperature over all 10 days against the usual and a table of each day. Times and days are in the city's own time zone. Nothing is filled in between the steps, because the stepper forecasts only every 6 hours.

## Engineering

- Data: only the channels and years asked for are downloaded, in blocks that line up with the bucket's chunks, so each pressure-level variable is read once for all of its levels. Finished blocks are recorded, so an interrupted download picks up where it stopped, and a channel is listed as available only once all of it is in. The downloader for the original files resumes the same way and checks that every hour of every year is present.
- Free GPUs: the CNNs trained on Google Colab and the stepper on Kaggle, from notebooks that clone this repository and call the same scripts. Kaggle runs continue with the browser closed.
- Resuming: training saves its full state after every epoch, and the shuffle depends only on the seed and the epoch, so a resumed run ends with exactly the weights an uninterrupted one would have. A time budget stops training before an epoch that would not finish inside the session limit, so a run always ends with a model.
- Safe checkpoints: saved models hold only tensors and plain values, so they load with PyTorch's safe loader, which refuses anything that could run code.
- Tests: 126 pytest tests cover the downloaders, metrics, baselines, normalization, models, rollouts, both training loops, single forecasts, the charts, the original data, the regridding, the open data, the live forecast and the city forecasts, on small fake datasets that need no network. ruff checks the style.
- The live job: on pull requests that touch the live forecast, the same GitHub Actions job runs a real forecast without publishing it, so the whole pipeline is tested on a clean machine before it goes live. It installs the CPU build of PyTorch, which is much smaller than the default.
- Reproducibility: every score in `results/` is written by a script and every figure is drawn from those files, and redrawing them gives byte-identical images. The trained stepper, downloaded from Kaggle, reproduces its Kaggle test scores on a laptop to within 0.02 percent.

## Limitations

- The models are trained and scored on the WeatherBench 2 data only, so their comparison with published models carries the data-version gap measured above. The stepper cannot be scored on the original data: its files have no sea-level pressure, and each multi-level field, such as temperature at all heights, is a separate download of about 27 to 30 GB.
- The grid is coarse. One cell is about 600 km wide at the equator, so the model cannot see storms, fronts or anything local.
- The stepper gives one forecast with no measure of how sure it is. Trained on squared error, a model like this is rewarded for hedging, which tends to smooth its forecasts at long lead times (Rasp et al. 2024). How much the stepper smooths is not measured here.
- The stepper's scores come from one training run with one random seed. Its validation score was still improving in the last epoch, so a longer run might score better.
- The comparison with and without rollouts is also one run each. The test scores average over far more forecasts than one epoch's validation score, and the gain has the same shape on all 23 fields, but how much it varies from seed to seed is not measured.
- Only RMSE is reported. WeatherBench also uses the anomaly correlation, which `metrics.py` implements but the results here do not include.
- The first network only sees Z500 and T850 and predicts one fixed lead time per trained network. Both CNNs ran to the 30-epoch limit with the validation loss still falling slowly.
- The live forecast is scored against the European weather centre's analysis rather than ERA5, so its scores are close to the test-year ones but not the same measure.
- The town forecasts are not checked against weather measured in the towns. The temperature shift corrects how a city usually differs from its area, not how a given day's weather does, and wind and pressure are for the whole area.
- GitHub pauses scheduled jobs in a public repository after 60 days without activity. The live forecast then stops until the job is turned back on in the Actions tab.

## References

- Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X. and Tian, Q. (2023). Accurate medium-range global weather forecasting with 3D neural networks. Nature 619.
- Clare, M. C. A., Jamil, O. and Morcrette, C. J. (2021). Combining distribution-based neural networks to predict weather forecast probabilities. Quarterly Journal of the Royal Meteorological Society 147.
- GeoNames geographical database, [geonames.org](https://www.geonames.org/), licensed under CC BY 4.0.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society 146.
- Lam, R. et al. (2023). Learning skillful medium-range global weather forecasting. Science 382.
- Rasp, S., Dueben, P. D., Scher, S., Weyn, J. A., Mouatadid, S. and Thuerey, N. (2020). WeatherBench: a benchmark data set for data-driven weather forecasting. Journal of Advances in Modeling Earth Systems 12. [arXiv:2002.00469](https://arxiv.org/abs/2002.00469)
- Rasp, S. and Thuerey, N. (2021). Data-driven medium-range weather prediction with a Resnet pretrained on climate simulations: a new model for WeatherBench. Journal of Advances in Modeling Earth Systems 13. [arXiv:2008.08626](https://arxiv.org/abs/2008.08626)
- Rasp, S. et al. (2024). WeatherBench 2: a benchmark for the next generation of data-driven global weather models. Journal of Advances in Modeling Earth Systems 16. [arXiv:2308.15560](https://arxiv.org/abs/2308.15560)
- Weyn, J. A., Durran, D. R. and Caruana, R. (2020). Improving data-driven global weather prediction using deep convolutional neural networks on a cubed sphere. Journal of Advances in Modeling Earth Systems 12.
- The WeatherBench leaderboard, [github.com/pangeo-data/WeatherBench](https://github.com/pangeo-data/WeatherBench)
