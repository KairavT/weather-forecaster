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
