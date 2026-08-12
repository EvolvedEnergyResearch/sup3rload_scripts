# Sup3rLoad production scripts

These are the Python scripts used to produce the weather-sensitive hourly load shapes and
validation statistics behind the Sup3rLoad dataset, described in:

> Jones, R., Buster, G., Haley, B., Murphy, C., and Torn, M. Hourly electricity load projections
> for the United States under future weather and electrification scenarios. (citation to be
> completed on publication)

The dataset itself (a NetCDF file plus supplementary CSV files) is deposited separately; see the
Data Availability section of the paper. The EnergyPATHWAYS demand model that integrates these
shapes is published at https://github.com/EvolvedEnergyResearch/EnergyPATHWAYS (Sup3rLoad branch).

## What these scripts are and are not

The scripts are published for transparency and to document exactly how the dataset was produced.
They are the scripts as run, lightly cleaned to remove commented-out and inactive code. They are
**not runnable as distributed** because the input data is not included in this repository.
Machine-specific directory paths have been replaced with `PATH_TO` placeholders; each script
declares the data roots it expects near the top of the file.

## Repository layout

| Folder | Paper section | Purpose |
|---|---|---|
| `hvac_regression/` | Methods 3.2, Technical Validation 6.1 and 6.2 | Train neural networks on ResStock and ComStock HVAC service demand, predict on Sup3rCC weather, convert to electricity with heat pump COP curves, and compile shapes for EnergyPATHWAYS |
| `ev_charging/` | Methods 3.3 | Interpolate EVI-Pro Lite charging profiles across temperature and apply to Sup3rCC weather |
| `data_center_cooling/` | Methods 3.4 | Physics-based data center cooling load shape from Sup3rCC dry-bulb temperature |
| `system_load/` | Methods 3.6.2, Technical Validation 6.4 | Train per-zone system load neural networks on detrended historical ReEDS load for hourly shape reconciliation |

Each folder has its own README describing the scripts and the order in which they were run.

## Input data sources

| Input | Source |
|---|---|
| ResStock 2024 Release 2 (Upgrade 8) and ComStock 2024 Release 2 (Upgrade 34) | https://data.openei.org/ (NREL End-Use Load Profiles) |
| Sup3rCC v0.2.2 downscaled weather (5 ESMs, 2000-2059) | https://data.openei.org/submissions/5839 |
| EVI-Pro Lite charging profiles | https://afdc.energy.gov/evi-x-toolbox (see `ev_charging/source.txt` for the exact configuration) |
| NOAA Integrated Surface Database (station weather) | https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database |
| NSRDB irradiance and station metadata | https://nsrdb.nrel.gov/ |
| Detrended ReEDS zone load, 2007-2023 | distributed with the EnergyPATHWAYS US database |

## Python environment

`requirements.txt` records the package versions used for training and prediction
(TensorFlow 2.17, Keras 3.9, pandas 1.5, polars 1.35, scikit-learn 1.2).

One script, `ev_charging/temperature_regression_sup3rcc.py`, imports two small dataframe helpers
(`remove_df_levels`, `level_specific_indexer`) from `RIO.util`, an internal Evolved Energy
Research package. These helpers remove or select levels of a pandas MultiIndex; the script's logic
does not otherwise depend on that package.

## Relationship to the original working directories

The HVAC and system load scripts were run from a single flat directory; they are organized here
into folders by pipeline stage. `ml_models.py` appears in both `hvac_regression/` and
`system_load/` because scripts in both folders import it. `get_time_zone.py` likewise appears in
each folder that shifts Sup3rCC weather from UTC to local time.

## License

MIT. See `LICENSE`.
