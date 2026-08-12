# HVAC load shape regression

Paper reference: Methods Section 3.2 (HVAC Load Shape Regression); Technical Validation
Sections 6.1 (regression quality) and 6.2 (extrapolation testing).

A separate neural network is trained for each county and building type to predict hourly heating
and cooling service demand (delivered kBtu) from weather features. Predictions on Sup3rCC weather
are converted to electricity with temperature-dependent heat pump COP curves and aggregated to
the intersection of state and IECC climate zone for EnergyPATHWAYS.

## Scripts, in run order

1. `train_res.py` / `train_com.py`. Train one model per county and building type on ResStock
   (5 building types, AMY2018 + TMY3) or ComStock (14 building types, AMY2018) service demand
   paired with matched NOAA station weather. Feature engineering (temperature lags, erfc-weighted
   soil and building thermal mass temperatures, trailing degree-hours, calendar encodings) lives
   in `format_training_data` and `add_calendar_attributes`; the erfc weight derivation is in
   `hourly_weights`.
2. `ml_models.py`. Network construction, training loop, and the 20-configuration hyperparameter
   search (`tune_neural_network`). Imported by the training scripts. The `random_forest` function
   was used in the model comparison described in Technical Validation Section 6.2 and is retained
   for reference.
3. `predict_res.py` / `predict_com.py`. Load saved models, predict on Sup3rCC weather for all
   5 climate models and 60 weather years, and apply the heat pump COP conversion with
   tier-specific backup cutoff temperatures (Section 3.2.3). `batch_predict.py` is a
   multiprocessing dispatcher that runs the same prediction units in parallel.
4. `get_r2.py`. Extract the training R-squared stored with each saved model to `r2_scores.csv`
   (run once with `sector = 'res'` and once with `sector = 'com'`). These scores are summarized
   in Technical Validation Section 6.1.
5. `compile_final_shapes_sup3rcc.py`. Sum county predictions to state by climate zone regions and
   write EnergyPATHWAYS shape files (`.csvd` folders of gzipped yearly CSVs). The `sector` loop
   list reflects the last run; it was run for both `'res'` and `'com'`.

## Data files included

- `2025-04_heat_pump_cop_curve.csv`. Heat pump COP versus dry-bulb temperature at 1 degree F
  intervals for the technology tiers described in Section 3.2.3.
- `matched_weather_locations.csv`. Lookup linking each EnergyPlus Weather (EPW) file named in the
  ResStock and ComStock metadata to its matched NOAA ISD station and coordinates (the spatial
  matching chain in Section 3.2.4).
- `ep_climate_state_geographies.csv`. The state by climate zone regions used for aggregation.

## Inputs not included

County-level ResStock and ComStock load parquet files and county weight files (derived from the
NREL End-Use Load Profiles data), NOAA station weather CSVs, and Sup3rCC weather CSVs. Paths to
these are declared as `PATH_TO` placeholders at the top of each script.
