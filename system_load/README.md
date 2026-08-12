# System load reconciliation neural networks

Paper reference: Methods Section 3.6.2 (Hourly Load Shape Reconciliation); Technical Validation
Section 6.4 (system load neural network performance).

A separate neural network is trained for each ReEDS balancing zone to predict hourly system load
from multi-station weather. Predictions on Sup3rCC weather provide the top-down load shape used
to correct systematic biases in the aggregated bottom-up subsector profiles within
EnergyPATHWAYS.

## Scripts, in run order

1. `train_system_load_data.py`. For each ReEDS zone, gather all NOAA stations within 100 km of
   the zone's county centroids (expanding in 50 km steps until at least 3 stations are found),
   concatenate per-station weather features, and train on detrended historical zone load. Default
   training years are 2016, 2017, 2018, 2019, 2022, and 2023; the `year_filter` dictionary lists
   the 12 zones trained on filtered subsets because of qualitative shifts in their load records
   (Section 3.6.2). Uses a linear output layer and 200 epochs (see `ml_models.py`).
2. `get_r2_load_data.py`. Extract each zone's training R-squared to `r2_scores.csv`. As run,
   `delete_bad_models = True` with a threshold of 0.85: models scoring below the threshold were
   deleted and retrained until every zone reached the quality reported in Technical Validation
   Section 6.4 (all 134 zones at or above 0.90).
3. `predict_system_load_data.py`. Apply each zone's model to Sup3rCC weather for all 5 climate
   models and 60 weather years and write the top-down shapes into the EnergyPATHWAYS database
   format.

`ml_models.py` is the same file as in `hvac_regression/`; it is duplicated here because these
scripts were originally run from the same directory and import it directly.

## Inputs not included

Processed NOAA station weather (2016-2023), the station match table, the detrended ReEDS load
file (`ReEDS_load_data_2007-2023_detrended.csv.gz`), and Sup3rCC weather CSVs. The detrending itself 
(an ordinary linear regression on time per zone, anchored to end-of-2023 levels) was applied upstream 
of these scripts and is described in Section 3.6.2.
