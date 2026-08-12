# Light-duty EV charging load shapes

Paper reference: Methods Section 3.3 (EV Charging Load Shapes).

Light-duty charging shapes are produced by interpolating EVI-Pro Lite profiles across
temperature. Profiles were downloaded at seven temperatures (-20 to +40 C) for the configuration
recorded in `source.txt` ("immediate slow as possible" charging behavior). A
`LinearNDInterpolator` over hour-of-day and daily mean temperature returns a 24-hour profile for
any temperature, separately for workdays and non-workdays.

## Scripts, in run order

1. `temperature_regression_sup3rcc.py`. Parse the EVI-Pro Lite downloads, build workday and
   non-workday interpolators, compute each county's daily mean Sup3rCC temperature (clamped to
   the -20 to +40 C range of the source profiles), apply monthly travel adjustment factors,
   weight by county household count, and sum to state by climate zone regions. Charging types are
   grouped into Residential (home L1 and L2), Commercial (public plus workplace), and Productive
   (workplace) dispatch feeders.
2. `compile_final_EV_shapes_sup3rcc.py`. Normalize the regional profiles and write
   EnergyPATHWAYS shape files (`.csvd` folder of gzipped yearly CSVs) per climate model.

## Data files included

- `county_households.csv`. Household count per county, used as aggregation weights.
- `ep_climate_state_geographies.csv`. The state by climate zone regions used for aggregation.
- `source.txt`. The EVI-Pro Lite URL and settings used for the profile downloads.

## Inputs not included

The EVI-Pro Lite profile downloads (`ev_profile_downloads/`), which can be regenerated from the
URL in `source.txt`, and the Sup3rCC weather CSVs.

Note: `temperature_regression_sup3rcc.py` imports two dataframe helpers (`remove_df_levels`,
`level_specific_indexer`) from `RIO.util`, an internal Evolved Energy Research package. They
remove or select levels of a pandas MultiIndex.
